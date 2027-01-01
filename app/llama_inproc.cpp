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
// engine#3848 item 1, serve half: the OpenAI surface answered from llama.cpp in this process.
//
// Why this file exists: today `1bit serve --backend llama` exec's `llama-server` as a child
// (app/serve.cpp:863-908). The single binary has to be the loader *and* the server (owner, 12-05),
// so the model, context and sampler chain live in this process and the HTTP surface is served from
// them: /health, /v1/models, /v1/chat/completions (one-shot and SSE).
//
// Deliberately one context behind one mutex — one request at a time. Real concurrency is item 3 and it
// needs a slot/context story; faking it here would bake the wrong shape into the diff.

#include "llama_inproc.h"

#include "gguf_meta.h"
#include "llama_backends.h"
#include "reasoning_budget_field.h"
#include "llama_reasoning.h"
#include "llama_threads.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "llama.h"
#if defined(ONEBIT_LLAMA_EMBED)
// The vendored reasoning-budget sampler (third_party/llama.cpp/common/reasoning-budget.h): this route has a
// llama_vocab and a llama_sampler chain it can sit on, so the budget is enforced by the same code llama-server uses,
// not by a mirror.
#include "reasoning-budget.h"
#endif
#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <unistd.h>
#include <cstdlib>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <string_view>
#include <ctime>
#include <condition_variable>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using json = nlohmann::json;

namespace {

struct inproc {
    // Keep the null-terminated selection alive for the lifetime of the model.
    ggml_backend_dev_t devices[2] = {};
    llama_model       * model   = nullptr;
    llama_context     * ctx     = nullptr;
    const llama_vocab * vocab   = nullptr;
    std::string         name;
    // The GGUF's chat_template, read once at load: it names the answer family (npu_answer_parser.h),
    // which decides the reasoning-channel tags the completion and chat routes split out.
    std::string         chat_template;
    int                 n_ctx   = 0;
    int                 n_batch = 0;   // what one llama_decode accepts; a prompt goes in as ONE batch
    int                 reasoning_budget = -1;  // --reasoning-budget default for chat requests without the field
    std::mutex          mu;
    // READABLE WITHOUT THE LOCK (review, 12-13): /health must answer while a generation holds g.mu, so the state a
    // readiness probe needs cannot be read through that mutex -- a probe that blocks for a 128-token completion is a
    // probe that times out and restarts a healthy server. Set on a successful load, cleared in close_locked().
    std::atomic<bool>   loaded{false};
};

inproc g;

// engine#3848 follow-up: all llama.cpp work that enters an OpenMP parallel region must run on ONE persistent
// thread.  ggml_graph_compute() with GGML_OPENMP uses `#pragma omp parallel` on the calling thread, and an OpenMP
// runtime creates a thread team for each new master thread; cpp-httplib serves each new TCP connection on a new
// worker thread, so a server whose handler decodes on that thread leaked 16 threads per request and slowed from
// 0.38 s to 0.6 s per 62-token completion (measured 2026-12-19).  llama-server avoids this by running all decode
// on its single server loop thread.  This worker is that thread for the in-process surface: every gen_start and
// gen_step runs here, so the same OpenMP team is reused for every request and every connection.
class infer_worker {
public:
    infer_worker() : th_([this] { loop(); }) {}
    ~infer_worker() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        if (th_.joinable()) th_.join();
    }
    infer_worker(const infer_worker &) = delete;
    infer_worker & operator=(const infer_worker &) = delete;

    void run(const std::function<void()> & fn) {
        if (std::this_thread::get_id() == th_.get_id()) {
            fn();
            return;
        }
        std::lock_guard<std::mutex> submit(submit_mu_);
        bool done = false;
        std::exception_ptr eptr;
        {
            std::lock_guard<std::mutex> lk(mu_);
            task_ = [&] {
                try { fn(); } catch (...) { eptr = std::current_exception(); }
                std::lock_guard<std::mutex> lk2(mu_);
                done = true;
            };
            has_ = true;
        }
        cv_.notify_all();
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return done; });
        }
        if (eptr) std::rethrow_exception(eptr);
    }

private:
    void loop() {
        for (;;) {
            std::function<void()> fn;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stop_ || has_; });
                if (stop_) return;
                fn = std::move(task_);
                has_ = false;
            }
            fn();
            cv_.notify_all();
        }
    }
    std::mutex submit_mu_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::function<void()> task_;
    bool has_ = false;
    bool stop_ = false;
    std::thread th_;
};

void run_on_infer_thread(const std::function<void()> & fn) {
    static infer_worker worker;
    worker.run(fn);
}

std::string detok(const llama_vocab * vocab, llama_token tok) {
    char buf[256];
    // `special=false`, matching llama-server's text surface: a control token that is not the model's EOG
    // would otherwise put `<|…|>` bytes into `content` (review note, 12-12).
    int n = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, /*special*/ false);
    if (n < 0) {  // buffer too small: llama.cpp returns the needed size negated
        std::string big(static_cast<size_t>(-n) + 1, '\0');
        if (llama_token_to_piece(vocab, tok, big.data(), static_cast<int>(big.size()), 0, false) > 0) {
            return big;
        }
        return {};
    }
    return std::string(buf, static_cast<size_t>(n));
}

// A generation in progress. Split out from the request handler so the same steps drive a one-shot
// response and an SSE stream instead of two copies of the decode loop.
// `gen` OWNS its sampler chain: the SSE abort path (client disconnects) never runs the completion
// path's free, only the releaser, so a raw pointer leaked one chain per abandoned stream (review,
// 12-12). A unique_ptr with llama_sampler_free as the deleter frees it wherever `gen` is destroyed --
// completion, error, or the stream state's destructor when httplib stops calling the provider.
struct sampler_deleter {
    void operator()(llama_sampler * p) const {
        if (p != nullptr) {
            llama_sampler_free(p);
        }
    }
};

#if defined(ONEBIT_LLAMA_EMBED)
// Tag / message text -> token ids the way the vendored server tokenizes them (add_special=false, parse_special=true)
static std::vector<llama_token> budget_tokenize(const llama_vocab * v, const std::string & text) {
    std::vector<llama_token> out(text.size() + 8);
    int n = llama_tokenize(v, text.c_str(), static_cast<int>(text.size()), out.data(),
                           static_cast<int>(out.size()), false, true);
    if (n < 0) {
        out.resize(static_cast<size_t>(-n));
        n = llama_tokenize(v, text.c_str(), static_cast<int>(text.size()), out.data(),
                           static_cast<int>(out.size()), false, true);
    }
    if (n > 0) out.resize(static_cast<size_t>(n));
    else out.clear();
    return out;
}
#endif

struct gen {
    std::unique_ptr<llama_sampler, sampler_deleter> smpl;
    bool            finished          = false;   // EOG seen, or n_predict reached
    bool            hit_eog           = false;   // 'stop' vs 'length' in finish_reason
    int             n_predict         = 0;       // resolved against the prompt; -1 becomes "as many as fit"
    int             prompt_tokens     = 0;
    int             completion_tokens = 0;
    // OpenAI `logprobs`: -1 off, else how many alternatives per token (top_logprobs). Read from the raw logits of
    // the step (the model's distribution, not the sampler's), as llama-server reports them, so a CPU and a GPU run
    // of this route can be compared token by token (tools/kat.py drift; engine#3883 found the route had none).
    int             n_logprobs        = -1;
    struct alt { llama_token tok; float lp; };
    struct step_lp { llama_token tok; float lp; std::vector<alt> top; };
    std::vector<step_lp> logprobs;
};

void gen_free(gen & s) { s.smpl.reset(); }

bool gen_start_impl(inproc & s, const std::string & prompt, int n_predict, float temperature, int top_k,
                    float top_p, gen & st, std::string & err, uint32_t seed = LLAMA_DEFAULT_SEED,
                    int budget = -1, const std::string & budget_message = "") {
    std::vector<llama_token> tokens(prompt.size() + 8);
    int n = llama_tokenize(s.vocab, prompt.c_str(), static_cast<int32_t>(prompt.size()), tokens.data(),
                           static_cast<int32_t>(tokens.size()), /*add_special*/ true,
                           /*parse_special*/ true);
    if (n < 0) {
        tokens.resize(static_cast<size_t>(-n));
        n = llama_tokenize(s.vocab, prompt.c_str(), static_cast<int32_t>(prompt.size()), tokens.data(),
                           static_cast<int32_t>(tokens.size()), true, true);
    }
    if (n <= 0) {
        err = "prompt produced no tokens";
        return false;
    }
    tokens.resize(static_cast<size_t>(n));

    // OpenAI spells "no limit" as max_tokens -1: fill what the context has left rather than return an
    // empty completion (review, 12-10).
    if (n_predict < 0) {
        n_predict = std::max(1, s.n_ctx - static_cast<int>(tokens.size()));
    }
    // The prompt goes in as one llama_batch: the pinned fork asserts `n_tokens_all <= cparams.n_batch`
    // (llama-context.cpp), and GGML_ABORT is not NDEBUG-gated, so a prompt over the cap used to kill the
    // process instead of answering 4xx. load() sizes n_batch for the context; this is the guard for a
    // request that still does not fit.
    if (static_cast<int>(tokens.size()) > s.n_batch) {
        err = "prompt (" + std::to_string(tokens.size()) + " tokens) exceeds the batch size " +
              std::to_string(s.n_batch) + "; raise --ctx or shorten the conversation";
        return false;
    }
    if (static_cast<int>(tokens.size()) + n_predict > s.n_ctx) {
        err = "prompt (" + std::to_string(tokens.size()) + " tokens) + n_predict (" +
              std::to_string(n_predict) + ") exceeds n_ctx " + std::to_string(s.n_ctx);
        return false;
    }

    // the request is the whole conversation: no session state to keep
    llama_memory_clear(llama_get_memory(s.ctx), true);

    st = gen{};
    st.n_predict     = n_predict;
    st.prompt_tokens = static_cast<int>(tokens.size());

    llama_sampler_chain_params sp = llama_sampler_chain_default_params();
    st.smpl.reset(llama_sampler_chain_init(sp));
#if defined(ONEBIT_LLAMA_EMBED)
    if (budget >= 0) {
        // Reasoning budget: the vendored sampler, first in the chain (its -INFINITY masking on every logit but the
        // forced token precedes top_k/top_p/temp/dist, so any sampler keeps the forced token). The forced sequence is
        // the optional message plus the model family's closing think tag; the prompt tokens are accepted first so a
        // prompt that already opened (or closed) the think block starts the sampler in the matching state, exactly as
        // the vendored server feeds its prefill tokens.
        const onebit::npu::answer_detail::FamilyTags tg =
            onebit::npu::answer_detail::tags_of(onebit::npu::answer_family_of_template(s.chat_template));
        std::vector<llama_tokens> starts{budget_tokenize(s.vocab, tg.think_open)};
        std::vector<llama_tokens> ends{budget_tokenize(s.vocab, tg.think_close)};
        llama_tokens forced;
        if (!budget_message.empty()) {
            const llama_tokens m = budget_tokenize(s.vocab, budget_message);
            forced.insert(forced.end(), m.begin(), m.end());
        }
        forced.insert(forced.end(), ends[0].begin(), ends[0].end());
        llama_sampler * rb = common_reasoning_budget_init(s.vocab, starts, ends, forced, budget);
        for (llama_token t : tokens) llama_sampler_accept(rb, t);
        llama_sampler_chain_add(st.smpl.get(), rb);
    }
#endif
    if (temperature <= 0.0f) {
        llama_sampler_chain_add(st.smpl.get(), llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(st.smpl.get(), llama_sampler_init_top_k(top_k));
        llama_sampler_chain_add(st.smpl.get(), llama_sampler_init_top_p(top_p, 1));
        llama_sampler_chain_add(st.smpl.get(), llama_sampler_init_temp(temperature));
        llama_sampler_chain_add(st.smpl.get(), llama_sampler_init_dist(seed));
    }

    llama_batch batch = llama_batch_get_one(tokens.data(), static_cast<int32_t>(tokens.size()));
    if (llama_decode(s.ctx, batch) != 0) {
        err = "llama_decode failed on the prompt";
        gen_free(st);
        return false;
    }
    return true;
}

// Produce one token. Returns false when the generation is over; the caller reads st.hit_eog and err.
// The limit is st.n_predict, resolved in gen_start against the prompt.
bool gen_step_impl(inproc & s, gen & st, std::string & piece, std::string & err) {
    if (st.finished) {
        return false;
    }
    if (st.completion_tokens >= st.n_predict) {
        st.finished = true;  // 'length'
        return false;
    }

    llama_token tok = llama_sampler_sample(st.smpl.get(), s.ctx, -1);
    if (st.n_logprobs >= 0) {
        const float * logits = llama_get_logits_ith(s.ctx, -1);
        const int     nv     = llama_vocab_n_tokens(s.vocab);
        if (logits != nullptr && nv > 0) {
            float mx = logits[0];
            for (int i = 1; i < nv; ++i) mx = std::max(mx, logits[i]);
            double sum = 0.0;
            for (int i = 0; i < nv; ++i) sum += std::exp(static_cast<double>(logits[i] - mx));
            const float lse = mx + static_cast<float>(std::log(sum));
            gen::step_lp e{tok, logits[tok] - lse, {}};
            const int k = std::min(st.n_logprobs, nv);
            if (k > 0) {
                std::vector<llama_token> idx(static_cast<size_t>(nv));
                for (int i = 0; i < nv; ++i) idx[static_cast<size_t>(i)] = i;
                std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                                  [&](llama_token a, llama_token b) { return logits[a] > logits[b]; });
                for (int i = 0; i < k; ++i) e.top.push_back({idx[static_cast<size_t>(i)], logits[idx[static_cast<size_t>(i)]] - lse});
            }
            st.logprobs.push_back(std::move(e));
        }
    }
    if (llama_vocab_is_eog(s.vocab, tok)) {
        st.finished = true;
        st.hit_eog  = true;
        return false;
    }
    // llama_sampler_sample() already accepted the token into the chain; accepting it again would advance a
    // stateful sampler (the reasoning budget) twice per token.
    piece = detok(s.vocab, tok);
    ++st.completion_tokens;

    // feed the token now so the next call samples from the updated state
    llama_batch batch = llama_batch_get_one(&tok, 1);
    if (llama_decode(s.ctx, batch) != 0) {
        err = "llama_decode failed at token " + std::to_string(st.completion_tokens);
        st.finished = true;
        return false;
    }
    return true;
}

bool gen_step(inproc & s, gen & st, std::string & piece, std::string & err) {
    bool ok = false;
    run_on_infer_thread([&] { ok = gen_step_impl(s, st, piece, err); });
    return ok;
}

// Model output is bytes, not text: one token piece can be half a UTF-8 sequence, and nlohmann's dump()
// THROWS on an invalid string (type_error.316) -- which terminated the process on the first non-ASCII
// token, on both the one-shot and the SSE path (found by tests/llama_inproc_test.py, 12-10). Replace:
// the client gets U+FFFD for a lone continuation byte instead of a dead server.
std::string dumps(const json & j) {
    return j.dump(-1, ' ', false, json::error_handler_t::replace);
}

std::string entry_id(const char * prefix) {
    static std::atomic<unsigned long> n{0};
    return std::string(prefix) + std::to_string(++n);
}

bool load(inproc & s, const std::string & path, const std::string & alias, int ngl, int n_ctx,
          std::string & err, const char * fa, const char * device) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    if (device) {
        ggml_backend_dev_t dev = ggml_backend_dev_by_name(device);
        if (!dev || (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU &&
                     ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_IGPU)) {
            err = std::string("requested GPU device is unavailable: ") + device;
            return false;
        }
        s.devices[0] = dev;
        mp.devices = s.devices;
    } else if (ngl == 0) {
        // A null list lets llama.cpp pick every GPU, even at zero layers. Pass an empty list
        // and clear any device left by an earlier model on the same in-process instance.
        s.devices[0] = nullptr;
        mp.devices = s.devices;
    }
    // Llama 4's end-of-message token is spelled <|eom|> (official id 200007, app/gguf_meta.h), which
    // llama.cpp's EOG auto-detect misses. When the vocabulary carries that spelling, pass llama.cpp's
    // own eom metadata override, the same key the llama-server route gets via --override-kv. The id is
    // found from the vocabulary text, never hard-coded; `eom_override` stays alive across the load call.
    llama_model_kv_override eom_override[2] = {};  // second slot is the zero-key sentinel the loader stops at
    if (const int eom = onebit::gguf_llama4_eom_token_id(path); eom >= 0) {
        eom_override[0].tag = LLAMA_KV_OVERRIDE_TYPE_INT;
        std::snprintf(eom_override[0].key, sizeof(eom_override[0].key), "%s", "tokenizer.ggml.eom_token_id");
        eom_override[0].val_i64 = eom;
        mp.kv_overrides = eom_override;
    }
    s.model = llama_model_load_from_file(path.c_str(), mp);
    if (s.model == nullptr) {
        err = "llama_model_load_from_file failed: " + path;
        return false;
    }

    llama_context_params cp = llama_context_default_params();
    if (ngl == 0) cp.op_offload = false;
    // The same `-fa` input the child is given (app/fa_default.h): "" leaves llama's AUTO, "on"/"off" set it. Without
    // this the in-process route resolved AUTO for architectures where serve passes "off" -- two inputs to one decision,
    // which is what engine#3709 was written about (review on #4392).
    if (fa != nullptr && *fa != '\0') {
        cp.flash_attn_type = (std::strcmp(fa, "off") == 0)      ? LLAMA_FLASH_ATTN_TYPE_DISABLED
                             : (std::strcmp(fa, "on") == 0)     ? LLAMA_FLASH_ATTN_TYPE_ENABLED
                                                                : LLAMA_FLASH_ATTN_TYPE_AUTO;
    }
    // n_ctx 0 is "the model's own", which is what the child arm did when no --ctx-size was given: resolve it from
    // the model rather than from a literal, and say it once so an arm can see the number without a device.
    const uint32_t ctx = n_ctx > 0 ? static_cast<uint32_t>(n_ctx)
                                   : static_cast<uint32_t>(llama_model_n_ctx_train(s.model));
    if (n_ctx <= 0)
        std::fprintf(stderr, "1bit serve: ctx %u is the model's own (no --ctx-size; --ctx N caps it)\n", ctx);
    cp.n_ctx   = ctx;
    // engine#3848 follow-up: llama_context_default_params() leaves n_threads/n_threads_batch at 4, while the
    // llama-server child uses common_cpu_get_num_math() (physical cores) and honours LLAMA_ARG_THREADS; on a
    // 16-core box the default in-process route therefore ran 4-threaded at 0.73x the child. Take the child's
    // rule so the default answers (and measures) the same way; the log line below prints the resolved values
    // because the test row compares them with the child's own `llama threadpool init, n_threads = N` line.
    const int n_threads = onebit::llama_threads::default_threads();
    cp.n_threads       = n_threads;
    cp.n_threads_batch = n_threads;
    // A prompt is ONE llama_batch here, and llama_decode asserts n_tokens <= n_batch: sizing the batch at a
    // fixed 2048 meant any conversation past 2048 tokens aborted the process on the shipped --ctx 4096
    // (review, 12-10). Item 3 revisits the batch for real concurrency; until then it tracks the context.
    cp.n_batch = std::max<int>(2048, static_cast<int>(ctx));
    // ONE output row, because this route reads exactly one: `llama_get_logits` for the last token of each request. Left
    // at 0 the pinned llama.cpp sets n_outputs_max = n_batch (src/llama-context.cpp:360) and sizes the logits buffer
    // n_vocab * n_outputs_max (llama-context.cpp:2350), so a 40960-token context on a 151936-vocab model asked for
    // 24.89 GB of host buffer on a 566 MB model -- invisible to the memory estimate, and it would have been the default
    // route's cost for every long-context GGUF (review, 12-13). 151936 * 1 * 4 B is 0.6 MB.
    cp.n_outputs_max = 1;
    cp.no_perf = true;
    s.ctx = llama_init_from_model(s.model, cp);
    if (s.ctx == nullptr) {
        // the model is already loaded and nothing else holds it: the caller's retry would leak it
        llama_model_free(s.model);
        s.model = nullptr;
        err = "llama_init_from_model failed";
        return false;
    }

    s.vocab   = llama_model_get_vocab(s.model);
    std::fprintf(stderr, "1bit serve: in-process n_threads = %d (n_threads_batch = %d)\n",
                 static_cast<int>(llama_n_threads(s.ctx)), static_cast<int>(llama_n_threads_batch(s.ctx)));
    s.n_ctx   = static_cast<int>(llama_n_ctx(s.ctx));
    // ASK THE CONTEXT, not the params: llama-context.cpp clamps what it keeps to min(n_ctx, n_batch), so
    // `--ctx 1024` gets an effective batch of 1024 no matter what was requested -- and a guard reading
    // cp.n_batch would pass a 1500-token prompt that then aborts in llama_decode (review, 12-11).
    s.n_batch = static_cast<int>(llama_n_batch(s.ctx));
    s.name    = alias.empty() ? "inproc" : alias;
    {
        const char * tmpl = llama_model_chat_template(s.model, nullptr);
        s.chat_template = tmpl ? tmpl : "";
    }
    return true;
}

bool gen_start(inproc & s, const std::string & prompt, int n_predict, float temperature, int top_k,
               float top_p, gen & st, std::string & err, uint32_t seed = LLAMA_DEFAULT_SEED,
               int budget = -1, const std::string & budget_message = "") {
    bool ok = false;
    run_on_infer_thread([&] {
        ok = gen_start_impl(s, prompt, n_predict, temperature, top_k, top_p, st, err, seed, budget, budget_message);
    });
    return ok;
}

// Build the prompt with the model's own template, so the tuning matches the GGUF. Falls back to a
// plain transcript when the GGUF has no template llama.cpp knows.
//
// engine#3883 (12-29): llama_chat_apply_template is llama.cpp's built-in matcher, not the Jinja renderer, so it
// never sees chat_template_kwargs. A request with enable_thinking: false got Qwen3's thinking-on prompt, the model
// spent max_tokens inside <think>, and the reply came back empty (kat: every short case, CPU and CUDA alike, 4
// prompt tokens short of llama-server's). When the GGUF's own template has that switch, add what it renders for
// false: the empty think block after the assistant prefix (same literal as app/npu_chatml.h kEmptyThink).
std::string make_prompt(const json & msgs, bool thinking_off = false) {
    std::vector<llama_chat_message> chat;
    std::vector<std::string>        keep;
    keep.reserve(msgs.size() * 2);
    for (const auto & m : msgs) {
        keep.push_back(m.value("role", "user"));
        keep.push_back(m.value("content", ""));
        chat.push_back({keep[keep.size() - 2].c_str(), keep[keep.size() - 1].c_str()});
    }

    const char * tmpl = llama_model_chat_template(g.model, nullptr);
    int32_t need = llama_chat_apply_template(tmpl, chat.data(), chat.size(), /*add_ass*/ true, nullptr, 0);
    if (need >= 0) {
        std::string prompt(static_cast<size_t>(need) + 1, '\0');
        int32_t got = llama_chat_apply_template(tmpl, chat.data(), chat.size(), true, prompt.data(),
                                                static_cast<int32_t>(prompt.size()));
        if (got > 0) {
            prompt.resize(static_cast<size_t>(got));
            static constexpr const char * kAssistant  = "<|im_start|>assistant\n";
            static constexpr const char * kEmptyThink = "<think>\n\n</think>\n\n";
            const std::string_view t = tmpl != nullptr ? std::string_view(tmpl) : std::string_view();
            if (thinking_off && t.find("enable_thinking") != std::string_view::npos &&
                prompt.size() >= std::strlen(kAssistant) &&
                prompt.compare(prompt.size() - std::strlen(kAssistant), std::string::npos, kAssistant) == 0)
                prompt += kEmptyThink;
            return prompt;
        }
    }

    std::string prompt;
    for (const auto & m : msgs) {
        prompt += m.value("role", "user") + std::string(": ") + m.value("content", "") + "\n";
    }
    prompt += "assistant:";
    return prompt;
}

}  // namespace

// ---- the API app/serve.cpp can call (item 2) -------------------------------------------------------

namespace {

// close() without taking the lock: open() holds it across its own close-then-load, and taking it twice
// would deadlock (std::mutex is not recursive).
void close_locked() {
    if (g.ctx != nullptr) {
        llama_free(g.ctx);
        g.ctx = nullptr;
    }
    if (g.model != nullptr) {
        llama_model_free(g.model);
        g.model = nullptr;
    }
    g.vocab   = nullptr;
    g.n_ctx   = 0;
    g.n_batch = 0;
    g.name.clear();
    g.chat_template.clear();
    g.loaded.store(false, std::memory_order_release);
}

}  // namespace


static bool open_with_device(const inproc_cfg & cfg, std::string & err, const char * device) {
    if (cfg.model == nullptr) {
        err = "no model given";
        return false;
    }
    llama_backend_init();  // idempotent in llama.cpp
    onebit::onebit_llama_load_out_of_tree_backends();  // after backend_init: see llama_backends.h
    std::lock_guard<std::mutex> lk(g.mu);
    close_locked();
    g.reasoning_budget = cfg.reasoning_budget;
    const bool ok = load(g, cfg.model, cfg.alias == nullptr ? std::string() : std::string(cfg.alias), cfg.ngl,
                         cfg.n_ctx, err, cfg.fa, device);
    // A FAILED load can leave a context behind: `load()` builds one before it knows the file is unusable, and this path
    // used to keep it -- while serve's fallback then started the child on the same weights, i.e. two copies resident at
    // once (the double-residency shape that OOM'd this box on 12-11, engine#4330). Unwind it here, where the failure is
    // known, rather than trusting every future early return in load() to do it (review, 12-13).
    if (!ok) close_locked();
    g.loaded.store(ok, std::memory_order_release);
    return ok;
}

bool onebit_llama_inproc_open(const inproc_cfg & cfg, std::string & err) {
    return open_with_device(cfg, err, nullptr);
}

void onebit_llama_inproc_close() {
    std::lock_guard<std::mutex> lk(g.mu);
    close_locked();
}

// Under the same lock as a reload: `ready()` reading g.ctx bare is a data race the moment anything reloads
// while llama-serve's thread pool is answering (review, 12-10).
bool onebit_llama_inproc_ready() {
    std::lock_guard<std::mutex> lk(g.mu);
    return g.ctx != nullptr && g.model != nullptr;
}

void onebit_llama_inproc_chat(const httplib::Request & req, httplib::Response & res) {
    auto fail = [&](int code, const std::string & msg) {
        res.status = code;
        res.set_content(
            dumps(json{{"error", {{"message", msg}, {"type", "invalid_request_error"}}}}),
            "application/json");
    };

    if (!onebit_llama_inproc_ready()) {
        return fail(503, "no model is loaded in this process");
    }

    // Parsing AND extraction are inside the try: nlohmann's `value()`/`get<T>()` THROW `type_error` when a
    // field has another type, and nothing here installs an httplib exception handler, so a single
    // `{"max_tokens": "8"}` used to reach std::terminate from a worker thread and take the server down
    // (review, 12-12). A wrong type is a request error, the same 400 as every other guard below.
    json body;
    // llama-server's default is n_predict -1 (no limit), and gen_start resolves -1 to "what the context
    // has left"; a fixed 256 cut every client that omits max_tokens (pr-agent got "completion 256" and a
    // truncated review on every request, engine, 12-18).
    int  n_predict   = -1;
    float temperature = 0.0f;
    int   top_k       = 40;
    float top_p       = 0.95f;
    bool  stream      = false;
    try {
        body = json::parse(req.body);
        if (!body.contains("messages") || !body["messages"].is_array()) {
            return fail(400, "messages[] is required");
        }
        if (body.contains("max_tokens")) {
            n_predict = body["max_tokens"].get<int>();
        }
        if (body.contains("temperature")) {
            temperature = body["temperature"].get<float>();
        }
        if (body.contains("top_k")) {
            top_k = body["top_k"].get<int>();
        }
        if (body.contains("top_p")) {
            top_p = body["top_p"].get<float>();
        }
        if (body.contains("stream")) {
            stream = body["stream"].get<bool>();
        }
    } catch (const std::exception & e) {
        return fail(400, e.what());
    }
    // Reasoning budget: on the Linux/embedded build the vendored sampler above enforces it (the field the
    // llama.cpp/HRX route takes); a build without llama-common keeps the 400 refusal. The route default from
    // --reasoning-budget applies when the request carries no field (or sends -1, llama-server's rule); a field
    // 0/N overrides the default.
    const onebit::ReasoningBudgetRequest rb = onebit::parse_reasoning_budget(body);
    if (rb.invalid) return fail(400, rb.error);
    const long long eff_tokens = onebit::effective_reasoning_budget(rb, g.reasoning_budget);
    const bool budget_on = eff_tokens >= 0;
    const std::string budget_field = rb.present ? rb.key : std::string("reasoning_budget_tokens");
    int budget = -1;
    std::string budget_message;
#if defined(ONEBIT_LLAMA_EMBED)
    if (budget_on) {
        budget = static_cast<int>(std::min<long long>(eff_tokens, 0x7fffffffLL));
        if (body.contains("reasoning_budget_message") && !body["reasoning_budget_message"].is_null()) {
            if (!body["reasoning_budget_message"].is_string())
                return fail(400, "reasoning_budget_message must be a string");
            budget_message = body["reasoning_budget_message"].get<std::string>();
        }
    }
#else
    if (budget_on) {
        if (const std::string why = onebit::reasoning_budget_refusal(body, "the in-process llama route"); !why.empty())
            return fail(400, why);
        return fail(400, budget_field + " " + std::to_string(eff_tokens) +
                             " is not supported on the in-process llama route: this build has no reasoning-budget "
                             "sampler, so the field would be silently ignored. Drop it, or send "
                             "chat_template_kwargs.enable_thinking: false to switch thinking off (the "
                             "llama.cpp/HRX route implements the budget)");
    }
#endif

    const json & msgs = body["messages"];
    bool thinking_off = false;  // chat_template_kwargs.enable_thinking: false (make_prompt); a non-boolean is a 400
    if (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object() &&
        body["chat_template_kwargs"].contains("enable_thinking")) {
        const json & et = body["chat_template_kwargs"]["enable_thinking"];
        if (!et.is_boolean()) return fail(400, "chat_template_kwargs.enable_thinking must be a boolean");
        thinking_off = !et.get<bool>();
    }
    int n_logprobs = -1;  // OpenAI: logprobs (bool) + top_logprobs (0..20)
    if (body.contains("logprobs") && !body["logprobs"].is_null()) {
        if (!body["logprobs"].is_boolean()) return fail(400, "logprobs must be a boolean");
        if (body["logprobs"].get<bool>()) {
            n_logprobs = 0;
            if (body.contains("top_logprobs") && !body["top_logprobs"].is_null()) {
                if (!body["top_logprobs"].is_number_integer()) return fail(400, "top_logprobs must be an integer");
                n_logprobs = body["top_logprobs"].get<int>();
                if (n_logprobs < 0 || n_logprobs > 20) return fail(400, "top_logprobs must be between 0 and 20");
            }
            if (stream) return fail(400, "logprobs is not supported with stream on the in-process llama route");
        }
    }
    const long long created  = static_cast<long long>(std::time(nullptr));  // OpenAI sends a unix time, not 0
    // -1 is the OpenAI spelling of "no limit" and is resolved against the prompt in gen_start; 0 asks for
    // no tokens at all, which is a request error rather than an empty completion (review, 12-10).
    if (n_predict == 0) {
        return fail(400, "max_tokens must be positive, or -1 for no limit");
    }
    const std::string id = entry_id("chatcmpl-inproc-");

    if (!stream) {
        std::string text, piece, err;
        gen st;
        {
            std::lock_guard<std::mutex> lk(g.mu);
            // the prompt is built HERE, under the lock: `make_prompt` reads `g.model` through
            // `llama_model_chat_template`, and open()/close() free it under this mutex (review, 12-12).
            const std::string prompt = make_prompt(msgs, thinking_off);
            if (!gen_start(g, prompt, n_predict, temperature, top_k, top_p, st, err, LLAMA_DEFAULT_SEED, budget,
                           budget_message)) {
                return fail(400, err);
            }
            st.n_logprobs = n_logprobs;
            while (gen_step(g, st, piece, err)) {
                text += piece;
            }
            json lp_content = json::array();
            for (const auto & e : st.logprobs) {
                json top = json::array();
                for (const auto & a : e.top) top.push_back({{"token", detok(g.vocab, a.tok)}, {"logprob", a.lp}});
                lp_content.push_back({{"token", detok(g.vocab, e.tok)}, {"logprob", e.lp}, {"top_logprobs", top}});
            }
            if (!err.empty()) {
                gen_free(st);
                return fail(500, err);
            }
            const bool hit_eog = st.hit_eog;
            const int  pt      = st.prompt_tokens;
            const int  ct      = st.completion_tokens;
            gen_free(st);

            // The child path splits a thinking model's output into reasoning_content + content (owner 12-13 15:00:
            // one binary must not change what a client sees). A model with no think block takes this path unchanged.
            const onebit::ReasonedText split = onebit::split_reasoning_for(text, g.chat_template);
            json message = {{"role", "assistant"}, {"content", split.content}};
            if (!split.reasoning.empty()) message["reasoning_content"] = split.reasoning;
            // cached_tokens is reported truthfully: this server clears its memory before every request, so it reuses
            // nothing and the count is 0 -- the field is present because clients read it to decide whether to re-send.
            json choice = {{"index", 0},
                           {"message", message},
                           // 'stop' only when the model emitted its own end token
                           {"finish_reason", hit_eog ? "stop" : "length"}};
            if (n_logprobs >= 0) choice["logprobs"] = {{"content", lp_content}};
            res.set_content(
                dumps(json{{"id", id},
                     {"object", "chat.completion"},
                     {"created", created},
                     {"model", g.name},
                     {"choices", json::array({choice})},
                     {"usage", {{"prompt_tokens", pt},
                                {"completion_tokens", ct},
                                {"total_tokens", pt + ct},
                                {"prompt_tokens_details", {{"cached_tokens", 0}}}}}}),
                "application/json");
        }
        return;
    }

    // SSE. The context is held for the whole stream: the lock is taken here and released when the last
    // reference to the state dies, i.e. when the response finishes or the client goes away.
    struct sse_state {
        std::unique_lock<std::mutex> lock;
        gen                          st{};
        bool                         sent_role = false;
        // Reasoning split for a STREAM: the one-shot parser itself (npu_answer_parser.h), driven by the family
        // the template declares, so a streamed reply and the one-shot body are the same split and gemma-4's
        // channel markers cannot stream out as content. A held-back tail is the parser's own, not a fixed window.
        onebit::npu::AnswerFamily   family = onebit::npu::AnswerFamily::qwen3;
        std::optional<onebit::npu::AnswerStream> stream;
        explicit sse_state(std::unique_lock<std::mutex> && lk) : lock(std::move(lk)) {}
    };

    auto        state = std::make_shared<sse_state>(std::unique_lock<std::mutex>(g.mu));
    std::string err;
    // same rule as the one-shot branch: `make_prompt` touches g.model, and the lock is already held by
    // the stream state here, so the prompt is built inside it rather than before it
    const std::string prompt = make_prompt(msgs, thinking_off);
    if (!gen_start(g, prompt, n_predict, temperature, top_k, top_p, state->st, err, LLAMA_DEFAULT_SEED, budget,
                   budget_message)) {
        state->lock.unlock();
        return fail(400, err);
    }
    state->family = onebit::npu::answer_family_of_template(g.chat_template);
    state->stream.emplace(state->family, /*tools_sent=*/false);

    res.set_chunked_content_provider(
        "text/event-stream",
        [state, id, created](size_t, httplib::DataSink & sink) {
            auto send = [&sink](const json & j) {
                const std::string chunk = "data: " + dumps(j) + "\n\n";
                return sink.write(chunk.c_str(), chunk.size());
            };
            // finish is a json, not a const char*: a null char* becomes std::string(nullptr) inside
            // nlohmann and terminates the process (it did, on the first SSE attempt).
            auto chunk = [&](const json & delta, const json & finish) {
                return json{{"id", id},
                            {"object", "chat.completion.chunk"},
                            {"created", created},
                            {"model", g.name},
                            {"choices", json::array({{{"index", 0},
                                                      {"delta", delta},
                                                      {"finish_reason", finish}}})}};
            };

            if (!state->sent_role) {
                state->sent_role = true;
                return send(chunk({{"role", "assistant"}}, json(nullptr)));
            }

            std::string piece, err;
            if (gen_step(g, state->st, piece, err)) {
                std::vector<std::pair<bool, std::string>> out;
                state->stream->feed(piece, out);
                for (const auto & [is_reasoning, part] : out) {
                    if (part.empty()) continue;
                    const json delta = is_reasoning ? json{{"reasoning_content", part}} : json{{"content", part}};
                    if (!send(chunk(delta, json(nullptr)))) return false;
                }
                return true;
            }
            {
                std::vector<std::pair<bool, std::string>> out;
                state->stream->finish(out);
                for (const auto & [is_reasoning, part] : out) {
                    if (part.empty()) continue;
                    const json delta = is_reasoning ? json{{"reasoning_content", part}} : json{{"content", part}};
                    send(chunk(delta, json(nullptr)));
                }
            }

            if (!err.empty()) {
                send(json{{"error", {{"message", err}, {"type", "server_error"}}}});
            } else {
                send(chunk(json::object(), state->st.hit_eog ? "stop" : "length"));
            }
            const char * done = "data: [DONE]\n\n";
            sink.write(done, std::strlen(done));
            gen_free(state->st);
            sink.done();
            return true;
        },
        [state](bool) { /* resource releaser: the context lock unlocks with the state */ });
}

static size_t complete_utf8(const std::string & s) {
    size_t lead = s.size();
    while (lead > 0 && s.size() - lead < 4 && (static_cast<unsigned char>(s[lead - 1]) & 0xC0) == 0x80) --lead;
    if (lead == 0) return s.size();
    const unsigned char c = static_cast<unsigned char>(s[lead - 1]);
    const size_t need = (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xE ? 3 : (c >> 3) == 0x1E ? 4 : 1;
    return s.size() - (lead - 1) >= need ? s.size() : lead - 1;
}

// /completion (llama.cpp) and /v1/completions (OpenAI). The prompt is used AS GIVEN: llama.cpp's handlers
// tokenize it with `tokenize_mixed` and no chat template (tools/server/server-common.cpp:992), which is exactly
// what `gen_start()` already does, so these two routes differ from /v1/chat/completions in their request and
// response shapes only -- not in how the model is driven. That is also why retiring the child path (serve_child,
// app/serve.cpp:3514) needs them: the in-process surface is a strict subset without them (engine#3847).
static void completion_common(const httplib::Request & req, httplib::Response & res, bool openai) {
    auto fail = [&](int code, const std::string & msg) {
        res.status = code;
        res.set_content(
            dumps(json{{"error", {{"message", msg}, {"type", "invalid_request_error"}}}}),
            "application/json");
    };
    if (!onebit_llama_inproc_ready()) {
        return fail(503, "no model is loaded in this process");
    }

    // Parsing and extraction inside the try, for the reason /v1/chat/completions documents: a wrong type THROWS
    // and nothing installs an httplib handler, so it would terminate the process from a worker thread.
    json  body;
    std::string prompt;
    // llama-server's /completion default is n_predict -1 (no limit), the same as the chat route (12-18).
    int   n_predict   = -1;
    float temperature = 0.0f;
    int   top_k       = 40;
    float top_p       = 0.95f;
    std::vector<std::string> stops;
    bool stream = false, include_usage = false;
    uint32_t seed = LLAMA_DEFAULT_SEED;
    try {
        body = json::parse(req.body);
        if (!body.contains("prompt")) {
            return fail(400, "prompt is required");
        }
        if (!body["prompt"].is_string()) {
            // llama.cpp accepts a list and answers one choice per prompt; this server holds ONE context behind one
            // mutex, so it would have to serialise them and number the choices. Refusing says so instead of
            // quietly answering the first, which is the silent-difference failure this lane keeps removing.
            return fail(400, "prompt must be a string: this server answers one prompt per request");
        }
        prompt = body["prompt"].get<std::string>();
        if (openai) {
            if (body.contains("max_tokens")) n_predict = body["max_tokens"].get<int>();
        } else {
            if (body.contains("n_predict")) n_predict = body["n_predict"].get<int>();
        }
        if (body.contains("temperature")) temperature = body["temperature"].get<float>();
        if (body.contains("top_k"))       top_k       = body["top_k"].get<int>();
        if (body.contains("top_p"))       top_p       = body["top_p"].get<float>();
        // `stop` is HONOURED (below), not ignored: llama.cpp stops on it, and a client that sends "stop": ["\n"] and
        // gets a full n_predict answer with finish_reason "stop" has been told nothing. String or array, up to 4, as
        // llama.cpp takes it.
        if (body.contains("stop") && !body["stop"].is_null()) {
            if (body["stop"].is_string()) {
                stops.push_back(body["stop"].get<std::string>());
            } else if (body["stop"].is_array()) {
                for (const json & one : body["stop"]) {
                    if (!one.is_string()) return fail(400, "stop[] entries must be strings");
                    stops.push_back(one.get<std::string>());
                }
            } else {
                return fail(400, "stop must be a string or an array of strings");
            }
            if (stops.size() > 4) return fail(400, "at most 4 stop strings, as llama.cpp accepts");
            for (const std::string & one : stops) {
                if (one.empty()) return fail(400, "an empty stop string stops immediately; drop it");
            }
        }
        if (body.contains("seed")) seed = body["seed"].get<uint32_t>();
        // Fields the child honours that would CHANGE what comes back if they were silently dropped. Refusing is the
        // same rule this route already applies to a prompt array: answering a different request without
        // saying so is the difference a client only finds after it has been switched over (review, 12-13).
        if (body.contains("grammar") && !body["grammar"].is_null())
            return fail(400, "grammar is not supported on this route yet (it would constrain sampling; send it to the "
                             "child path until it is implemented here)");
        if (body.contains("json_schema") && !body["json_schema"].is_null())
            return fail(400, "json_schema is not supported on this route yet (see grammar)");
        if (body.contains("n_probs") && body["n_probs"].get<int>() > 0)
            return fail(400, "n_probs is not supported on this route yet (no logprobs are returned)");
        if (body.contains("n_keep") && body["n_keep"].get<int>() != 0)
            return fail(400, "n_keep is not supported on this route yet (each request re-evaluates its whole prompt)");
        if (body.contains("slot_id") && body["slot_id"].get<int>() != 0)
            return fail(400, "slot_id: this server has one context, so only slot 0 exists");
        if (body.contains("repeat_penalty") && body["repeat_penalty"].get<float>() != 1.0f)
            return fail(400, "repeat_penalty is not supported on this route yet: it changes the sampled token, so "
                             "ignoring it would answer a different request");
        {
            const onebit::ReasoningBudgetRequest rb = onebit::parse_reasoning_budget(body);
            if (rb.invalid) return fail(400, rb.error);
            // a field 0/N or the route default (--reasoning-budget N) cannot apply to a raw completion; -1 is
            // neutral only when no default is set (the same rule as every route)
            if (onebit::effective_reasoning_budget(rb, g.reasoning_budget) >= 0) {
                const std::string key = rb.present ? rb.key : std::string("reasoning_budget_tokens");
                return fail(400, onebit::reasoning_budget_raw_completion_refusal(key));
            }
        }
        // Accepted and inert, and named rather than dropped: `cache_prompt` asks for prefix reuse, and this server clears
        // the memory before every request, so honouring it is impossible and ignoring it cannot change the ANSWER.
        stream = body.value("stream", false);
        if (stream && !openai) return fail(400, "stream is not supported on /completion");
        if (openai && body.contains("stream_options") && !body["stream_options"].is_null()) {
            if (!stream || !body["stream_options"].is_object())
                return fail(400, "stream_options requires stream=true and a JSON object");
            include_usage = body["stream_options"].value("include_usage", false);
        }
    } catch (const std::exception & e) {
        return fail(400, e.what());
    }
    if (n_predict == 0) {
        // the field's own name per route: /completion takes n_predict, the OpenAI shape takes max_tokens (review, 12-13)
        return fail(400, std::string(openai ? "max_tokens" : "n_predict") +
                             " must be positive, or -1 for no limit");
    }

    const long long created = static_cast<long long>(std::time(nullptr));
    const std::string id    = entry_id(openai ? "cmpl-inproc-" : "cmpl-legacy-inproc-");
    if (stream) {
        // Validate and decode the prompt before committing the SSE headers. Like chat, keep
        // the context locked until httplib releases the provider, including on disconnect.
        struct stream_state {
            std::unique_lock<std::mutex> lock{g.mu};
            gen st;
        };
        auto state = std::make_shared<stream_state>();
        std::string error;
        if (!gen_start(g, prompt, n_predict, temperature, top_k, top_p, state->st, error, seed))
            return fail(400, error);

        res.set_chunked_content_provider("text/event-stream",
            [state, id, created, stops, include_usage](size_t, httplib::DataSink & sink) {
                auto send = [&](const json & event) {
                    const std::string wire = "data: " + dumps(event) + "\n\n";
                    return sink.write(wire.data(), wire.size());
                };
                json event{{"id", id}, {"object", "text_completion"}, {"created", created}, {"model", g.name}};
                if (include_usage) event["usage"] = nullptr;
                auto chunk = [&](const std::string & text, const json & finish) {
                    event["choices"] = json::array({{{"index", 0}, {"text", text}, {"logprobs", nullptr},
                                                     {"finish_reason", finish}}});
                    return send(event);
                };

                auto & st = state->st;
                onebit::npu::AnswerStream answer(onebit::npu::answer_family_of_template(g.chat_template), false);
                std::string pending, piece, err;
                // Match stops on raw bytes before splitting reasoning, just like the JSON route.
                for (;;) {
                    const bool more = gen_step(g, st, piece, err);
                    if (!err.empty()) {
                        if (!send(json{{"error", {{"message", err}, {"type", "server_error"}}}})) return false;
                        break;
                    }
                    if (more) pending += piece;
                    size_t cut = std::string::npos;
                    for (const auto & stop : stops) cut = std::min(cut, pending.find(stop));
                    const bool stopped = cut != std::string::npos;
                    if (stopped) pending.resize(cut);
                    const bool final = stopped || !more;
                    size_t safe = pending.size();
                    if (!final) {
                        // Only hold a suffix that could still become a stop, or an incomplete UTF-8 code point.
                        for (const auto & stop : stops) {
                            const size_t n = std::min(pending.size(), stop.size() - 1);
                            for (size_t at = pending.size() - n; at < safe; ++at) {
                                if (pending.compare(at, std::string::npos, stop, 0, pending.size() - at) == 0) {
                                    safe = at;
                                    break;
                                }
                            }
                        }
                        safe = complete_utf8(pending.substr(0, safe));
                    }
                    std::vector<std::pair<bool, std::string>> parts;
                    answer.feed(pending.substr(0, safe), parts);
                    pending.erase(0, safe);
                    if (final) answer.finish(parts);
                    for (const auto & [reasoning, text] : parts) {
                        if (!reasoning && !text.empty() && !chunk(text, nullptr)) return false;
                    }
                    if (!final) continue;
                    if (!chunk("", stopped || st.hit_eog ? "stop" : "length")) return false;
                    if (include_usage) {
                        event["choices"] = json::array();
                        event["usage"] = {{"prompt_tokens", st.prompt_tokens},
                                          {"completion_tokens", st.completion_tokens},
                                          {"total_tokens", st.prompt_tokens + st.completion_tokens},
                                          {"prompt_tokens_details", {{"cached_tokens", 0}}}};
                        if (!send(event)) return false;
                    }
                    break;
                }
                constexpr char done[] = "data: [DONE]\n\n";
                if (!sink.write(done, sizeof(done) - 1)) return false;
                sink.done();
                return true;
            });
        return;
    }

    std::string text, piece, err;
    gen st;
    {
        std::lock_guard<std::mutex> lk(g.mu);
        if (!gen_start(g, prompt, n_predict, temperature, top_k, top_p, st, err, seed)) {
            return fail(400, err);
        }
        bool hit_stop = false;
        while (gen_step(g, st, piece, err)) {
            text += piece;
            // A stop string ends the answer where it appears, as the child does -- and it is cut from the text, because
            // llama.cpp does not return the stopping sequence.
            size_t cut = std::string::npos;
            for (const std::string & one : stops) {
                const size_t at = text.find(one);
                if (at != std::string::npos && (cut == std::string::npos || at < cut)) cut = at;
            }
            if (cut != std::string::npos) {
                text.resize(cut);
                hit_stop = true;
                break;
            }
        }
        if (!err.empty()) {
            gen_free(st);
            return fail(500, err);
        }
        const bool hit_eog = st.hit_eog || hit_stop;
        const int  pt      = st.prompt_tokens;
        const int  ct      = st.completion_tokens;
        gen_free(st);

        // The answer family's own reasoning markers are not text: a gemma-4 completion otherwise returns
        // "a<|channel>thought\n<channel|>The capital…" in `text` (BACKLOG line 374). Same splitter as the
        // chat route, so `text` and the chat route's `content` are the same answer.
        text = onebit::split_reasoning_for(text, g.chat_template).content;

        if (openai) {
            res.set_content(
                dumps(json{{"id", id},
                           {"object", "text_completion"},
                           {"created", created},
                           {"model", g.name},
                           {"choices", json::array({{{"index", 0},
                                                     {"text", text},
                                                     {"logprobs", nullptr},
                                                     {"finish_reason", hit_eog ? "stop" : "length"}}})},
                           {"usage", {{"prompt_tokens", pt},
                                      {"completion_tokens", ct},
                                      {"total_tokens", pt + ct},
                                      // truthful: memory is cleared per request, so nothing is ever reused
                                      {"prompt_tokens_details", {{"cached_tokens", 0}}}}}}),
                "application/json");
            return;
        }
        // llama.cpp's own shape. It emits more than this (per-token timings, `prompt` echo, `stopping_word`,
        // `probs`/`logprobs`); what is here is the subset clients read, plus the counters, and the omission is
        // named rather than passed off as parity.
        res.set_content(dumps(json{{"content", text},
                                   {"stop", hit_eog},
                                   {"model", g.name},
                                   {"tokens_predicted", ct},
                                   {"tokens_evaluated", pt},
                                   {"truncated", false},
                                   {"id_slot", 0},
                                   {"generation_settings",
                                    {{"n_predict", n_predict},
                                     {"temperature", temperature},
                                     {"top_k", top_k},
                                     {"top_p", top_p}}},
                                   {"timings", {{"prompt_n", pt}, {"predicted_n", ct}}}}),
                        "application/json");
    }
}

// serve's in-process route calls these (app/serve.cpp): one implementation for both entry points, so `1bit serve` and
// `1bit llama-serve` cannot answer differently.
void onebit_llama_inproc_completion(const httplib::Request & req, httplib::Response & res, bool openai) {
    completion_common(req, res, openai);
}

// ---- the subcommand -------------------------------------------------------------------------------

int onebit_llama_serve_main(int argc, char ** argv) {
    const char * model_path = nullptr;
    const char * device = nullptr;
    std::string  alias;
    int          ngl   = 999;
    int          n_ctx = 4096;
    int          port  = 8081;
    int          reasoning_budget = -1;
    std::string  host  = "127.0.0.1";

    for (int i = 0; i < argc; ++i) {  // main.cpp hands us argv+2: argv[0] is the first option
        const char * a = argv[i];
        auto next = [&](const char * what) -> const char * {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "1bit llama-serve: %s needs a value\n", what);
                std::exit(2);
            }
            return argv[++i];
        };
        if      (!std::strcmp(a, "--model")) model_path = next("--model");
        else if (!std::strcmp(a, "--alias")) alias      = next("--alias");
        else if (!std::strcmp(a, "--device")) device     = next("--device");
        else if (!std::strcmp(a, "--ngl"))   ngl        = std::atoi(next("--ngl"));
        else if (!std::strcmp(a, "--ctx"))   n_ctx      = std::atoi(next("--ctx"));
        else if (!std::strcmp(a, "--port"))  port       = std::atoi(next("--port"));
        else if (!std::strcmp(a, "--host"))  host       = next("--host");
        else if (!std::strcmp(a, "--reasoning-budget")) {
            const char * v = next("--reasoning-budget");
            char * end = nullptr;
            errno = 0;
            long n = std::strtol(v, &end, 10);
            if (errno != 0 || end == v || *end != '\0' || n < -1 || n > 0x7fffffffL) {
                std::fprintf(stderr, "1bit llama-serve: --reasoning-budget takes -1 (no default/unrestricted), 0 "
                                     "(close the thinking block at once) or N > 0 tokens, not '%s'\n", v);
                return 2;
            }
            reasoning_budget = int(n);
        }
        else if (!std::strcmp(a, "-h") || !std::strcmp(a, "--help")) {
            std::printf("usage: 1bit llama-serve --model M.gguf [--alias NAME] [--device GPU_NAME] [--ngl N] [--ctx N]"
                        " [--host H] [--port P]\n"
                        "       [--reasoning-budget N]  default thinking budget for chat requests without the field\n"
                        "                               (-1 no default/unrestricted, 0 close at once, N > 0 tokens;\n"
                        "                               a request field 0/N overrides it, a request -1 means use\n"
                        "                               this default)\n");
            return 0;
        } else {
            std::fprintf(stderr, "1bit llama-serve: unknown argument %s\n", a);
            return 2;
        }
    }
    if (model_path == nullptr) {
        std::fprintf(stderr, "1bit llama-serve: --model is required\n");
        return 2;
    }

    std::string err;
    inproc_cfg  cfg{model_path, alias.c_str(), ngl, n_ctx, nullptr, reasoning_budget};
    if (device && (!*device || ngl == 0)) {
        std::fprintf(stderr, "1bit llama-serve: --device requires a GPU name and nonzero --ngl\n");
        return 2;
    }
    if (!open_with_device(cfg, err, device)) {
        std::fprintf(stderr, "1bit llama-serve: %s\n", err.c_str());
        return 1;
    }

    char desc[256] = {0};
    llama_model_desc(g.model, desc, sizeof(desc));
    std::printf("1bit llama-serve: %s | n_ctx=%d ngl=%d | %s:%d\n", desc, g.n_ctx, ngl, host.c_str(), port);

    httplib::Server svr;

    // The child path's health is state, not a constant: while loading it is 503 "loading", and a dead backend child is
    // 503 "error". A probe pointed at this server must not get 200 in states where the child says 503 -- that is a
    // supervisor that stops restarting a wedged process (review, 12-13). One handler for both routes so they cannot
    // drift, and it reads `loaded` rather than `ready()`: ready() takes g.mu, which a generation holds.
    auto health = [](const httplib::Request &, httplib::Response & res) {
        if (!g.loaded.load(std::memory_order_acquire)) {
            res.status = 503;
            res.set_content(R"({"status":"loading"})", "application/json");
            return;
        }
        res.set_content(R"({"status":"ok"})", "application/json");
    };
    svr.Get("/health", health);

    // engine#3847 / P2: serve_child answers /v1/health as well, and several probes prefer it to /health. Same handler,
    // so "answers like /health" is true by construction rather than by two copies of a constant.
    svr.Get("/v1/health", health);

    svr.Get("/v1/models", [](const httplib::Request &, httplib::Response & res) {
        const long long created = static_cast<long long>(std::time(nullptr));
        json body = {{"object", "list"},
                     {"data", json::array({{{"id", g.name}, {"object", "model"},
                                            {"owned_by", "1bit-inproc"}, {"created", created}}})}};
        res.set_content(dumps(body), "application/json");
    });

    svr.Post("/v1/chat/completions", onebit_llama_inproc_chat);
    svr.Post("/v1/completions", [](const httplib::Request & req, httplib::Response & res) {
        completion_common(req, res, /*openai=*/true);
    });
    svr.Post("/completion", [](const httplib::Request & req, httplib::Response & res) {
        completion_common(req, res, /*openai=*/false);
    });

    // --port 0: the kernel picks and we print what it picked, so a test (or any caller) never has to pick a
    // port and release it before the server takes it (engine#1485's rule for `1bit serve`).
    if (port == 0) {
        const int bound = svr.bind_to_any_port(host.c_str());
        if (bound <= 0) {
            std::fprintf(stderr, "1bit llama-serve: cannot bind %s:0\n", host.c_str());
            return 1;
        }
        std::printf("1bit llama-serve: listening on http://%s:%d (in-process, no child)\n", host.c_str(), bound);
        std::fflush(stdout);
        if (!svr.listen_after_bind()) {
            std::fprintf(stderr, "1bit llama-serve: failed while serving on %s:%d\n", host.c_str(), bound);
            return 1;
        }
        return 0;
    }
    std::printf("1bit llama-serve: listening on http://%s:%d (in-process, no child)\n", host.c_str(), port);
    std::fflush(stdout);
    if (!svr.listen(host.c_str(), port)) {
        std::fprintf(stderr, "1bit llama-serve: cannot bind %s:%d\n", host.c_str(), port);
        return 1;
    }
    return 0;
}
