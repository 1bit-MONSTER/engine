// engine#3848 item 1, serve half: the OpenAI surface answered from llama.cpp in this process.
//
// Why this file exists: today `1bit serve --backend llama` exec's `llama-server` as a child
// (app/serve.cpp:863-908). The single binary has to be the loader *and* the server (owner, 12-05),
// so the model, context and sampler chain live in this process and the HTTP surface is served from
// them. This is the smallest complete loop that makes that true: /v1/models, /health and a
// non-streaming /v1/chat/completions. Streaming, and folding the NPU/loom routes onto the same
// loop, come after this answers.

#include "llama_inproc.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "llama.h"
#include "ggml-backend.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

using json = nlohmann::json;

namespace {

struct inproc {
    llama_model   * model = nullptr;
    llama_context * ctx   = nullptr;
    const llama_vocab * vocab = nullptr;
    std::string     name;         // model alias served on /v1/models
    int             n_ctx = 0;
    std::mutex      mu;           // one context: serialize requests rather than corrupt the KV cache
};

inproc g;

std::string detok(const llama_vocab * vocab, llama_token tok) {
    char buf[256];
    int n = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, /*special*/ true);
    if (n < 0) {
        std::string big(static_cast<size_t>(-n) + 1, '\0');
        if (llama_token_to_piece(vocab, tok, big.data(), static_cast<int>(big.size()), 0, true) > 0) {
            return big;
        }
        return {};
    }
    return std::string(buf, static_cast<size_t>(n));
}

// One completion, in process. Returns nullopt and fills `err` on failure.
bool complete(inproc & s, const std::string & prompt, int n_predict, float temperature, int top_k,
              float top_p, std::string & out, int & prompt_tokens, int & completion_tokens,
              bool & hit_eog, std::string & err) {
    std::vector<llama_token> tokens = [&] {
        std::vector<llama_token> t(prompt.size() + 8);
        int n = llama_tokenize(s.vocab, prompt.c_str(), static_cast<int32_t>(prompt.size()),
                               t.data(), static_cast<int32_t>(t.size()), /*add_special*/ true,
                               /*parse_special*/ true);
        if (n < 0) {  // buffer too small: llama.cpp returns -needed
            t.resize(static_cast<size_t>(-n));
            n = llama_tokenize(s.vocab, prompt.c_str(), static_cast<int32_t>(prompt.size()),
                               t.data(), static_cast<int32_t>(t.size()), true, true);
        }
        if (n <= 0) { return std::vector<llama_token>(); }
        t.resize(static_cast<size_t>(n));
        return t;
    }();

    if (tokens.empty()) { err = "prompt produced no tokens"; return false; }
    if (static_cast<int>(tokens.size()) + n_predict > s.n_ctx) {
        err = "prompt (" + std::to_string(tokens.size()) + " tokens) + n_predict (" +
              std::to_string(n_predict) + ") exceeds n_ctx " + std::to_string(s.n_ctx);
        return false;
    }

    // fresh cache per request: the request is the whole conversation (no session state yet)
    llama_memory_clear(llama_get_memory(s.ctx), true);

    llama_sampler_chain_params sp = llama_sampler_chain_default_params();
    llama_sampler * smpl = llama_sampler_chain_init(sp);
    if (temperature <= 0.0f) {
        llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(smpl, llama_sampler_init_top_k(top_k));
        llama_sampler_chain_add(smpl, llama_sampler_init_top_p(top_p, 1));
        llama_sampler_chain_add(smpl, llama_sampler_init_temp(temperature));
        llama_sampler_chain_add(smpl, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    }

    prompt_tokens = static_cast<int>(tokens.size());
    hit_eog = false;
    bool ok = true;
    llama_batch batch = llama_batch_get_one(tokens.data(), static_cast<int32_t>(tokens.size()));
    int produced = 0;
    while (produced < n_predict) {
        if (llama_decode(s.ctx, batch) != 0) { err = "llama_decode failed"; ok = false; break; }

        llama_token tok = llama_sampler_sample(smpl, s.ctx, -1);
        if (llama_vocab_is_eog(s.vocab, tok)) { hit_eog = true; break; }
        llama_sampler_accept(smpl, tok);
        out += detok(s.vocab, tok);
        ++produced;

        batch = llama_batch_get_one(&tok, 1);
    }
    llama_sampler_free(smpl);
    completion_tokens = produced;
    return ok;
}

std::string entry_id(const char * prefix) {
    static std::atomic<unsigned long> n{0};
    return std::string(prefix) + std::to_string(++n);
}

bool load(inproc & s, const char * path, const std::string & alias, int ngl, int n_ctx,
          std::string & err) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    s.model = llama_model_load_from_file(path, mp);
    if (s.model == nullptr) { err = std::string("llama_model_load_from_file failed: ") + path; return false; }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx   = static_cast<uint32_t>(n_ctx);
    cp.n_batch = 2048;   // a prompt is one batch here; #3848 item 3 revisits this for real concurrency
    cp.no_perf = true;
    s.ctx = llama_init_from_model(s.model, cp);
    if (s.ctx == nullptr) { err = "llama_init_from_model failed"; return false; }

    s.vocab = llama_model_get_vocab(s.model);
    s.n_ctx = static_cast<int>(llama_n_ctx(s.ctx));
    s.name  = alias.empty() ? "inproc" : alias;
    return true;
}

}  // namespace

int onebit_llama_serve_main(int argc, char ** argv) {
    const char * model_path = nullptr;
    std::string  alias;
    int          ngl   = 999;
    int          n_ctx = 4096;
    int          port  = 8081;
    std::string  host  = "127.0.0.1";

    for (int i = 0; i < argc; ++i) {   // main.cpp hands us argv+2: argv[0] is the first option
        const char * a = argv[i];
        auto next = [&](const char * what) -> const char * {
            if (i + 1 >= argc) { std::fprintf(stderr, "1bit llama-serve: %s needs a value\n", what); std::exit(2); }
            return argv[++i];
        };
        if      (!std::strcmp(a, "--model"))  model_path = next("--model");
        else if (!std::strcmp(a, "--alias"))  alias      = next("--alias");
        else if (!std::strcmp(a, "--ngl"))    ngl        = std::atoi(next("--ngl"));
        else if (!std::strcmp(a, "--ctx"))    n_ctx      = std::atoi(next("--ctx"));
        else if (!std::strcmp(a, "--port"))   port       = std::atoi(next("--port"));
        else if (!std::strcmp(a, "--host"))   host       = next("--host");
        else if (!std::strcmp(a, "-h") || !std::strcmp(a, "--help")) {
            std::printf("usage: 1bit llama-serve --model M.gguf [--alias NAME] [--ngl N] [--ctx N]"
                        " [--host H] [--port P]\n");
            return 0;
        }
        else { std::fprintf(stderr, "1bit llama-serve: unknown argument %s\n", a); return 2; }
    }
    if (model_path == nullptr) {
        std::fprintf(stderr, "1bit llama-serve: --model is required\n");
        return 2;
    }

    llama_backend_init();

    std::string err;
    if (!load(g, model_path, alias, ngl, n_ctx, err)) {
        std::fprintf(stderr, "1bit llama-serve: %s\n", err.c_str());
        return 1;
    }

    char desc[256] = {0};
    llama_model_desc(g.model, desc, sizeof(desc));
    std::printf("1bit llama-serve: %s | n_ctx=%d ngl=%d | %s:%d\n", desc, g.n_ctx, ngl, host.c_str(), port);

    httplib::Server svr;

    svr.Get("/health", [](const httplib::Request &, httplib::Response & res) {
        res.set_content(R"({"status":"ok"})", "application/json");
    });

    svr.Get("/v1/models", [](const httplib::Request &, httplib::Response & res) {
        json body = {{"object", "list"},
                     {"data", json::array({{{"id", g.name}, {"object", "model"},
                                            {"owned_by", "1bit-inproc"},
                                            {"created", 0}}} )}};
        res.set_content(body.dump(), "application/json");
    });

    svr.Post("/v1/chat/completions", [](const httplib::Request & req, httplib::Response & res) {
        auto fail = [&](int code, const std::string & msg) {
            res.status = code;
            res.set_content(json{{"error", {{"message", msg}, {"type", "invalid_request_error"}}}}.dump(),
                            "application/json");
        };

        json body;
        try { body = json::parse(req.body); } catch (const std::exception & e) { return fail(400, e.what()); }

        const json * msgs = nullptr;
        if (body.contains("messages") && body["messages"].is_array()) { msgs = &body["messages"]; }
        if (msgs == nullptr) { return fail(400, "messages[] is required"); }
        if (body.value("stream", false)) { return fail(400, "stream is not implemented in-process yet (#3848)"); }

        // the model's own template, so the prompt matches what the GGUF was trained with
        std::vector<llama_chat_message> chat;
        std::vector<std::string>       keep;   // llama_chat_message holds pointers: keep the strings alive
        keep.reserve(msgs->size() * 2);
        for (const auto & m : *msgs) {
            keep.push_back(m.value("role", "user"));
            keep.push_back(m.value("content", ""));
            chat.push_back({keep[keep.size() - 2].c_str(), keep[keep.size() - 1].c_str()});
        }

        const char * tmpl = llama_model_chat_template(g.model, nullptr);
        std::string prompt;
        int32_t need = llama_chat_apply_template(tmpl, chat.data(), chat.size(), /*add_ass*/ true,
                                                 nullptr, 0);
        if (need < 0) {
            // no usable template (or an unsupported one): fall back to a plain role/content transcript
            for (const auto & m : *msgs) {
                prompt += m.value("role", "user") + std::string(": ") + m.value("content", "") + "\n";
            }
            prompt += "assistant:";
        } else {
            prompt.resize(static_cast<size_t>(need) + 1);
            int32_t got = llama_chat_apply_template(tmpl, chat.data(), chat.size(), true,
                                                    prompt.data(), static_cast<int32_t>(prompt.size()));
            if (got <= 0) { return fail(500, "llama_chat_apply_template failed"); }
            prompt.resize(static_cast<size_t>(got));
        }

        const int   n_predict   = body.value("max_tokens", 256);
        const float temperature = body.contains("temperature") ? body["temperature"].get<float>() : 0.0f;
        const int   top_k       = body.value("top_k", 40);
        const float top_p       = body.contains("top_p") ? body["top_p"].get<float>() : 0.95f;

        std::string text, err;
        int  prompt_tokens = 0, completion_tokens = 0;
        bool hit_eog = false;
        {
            std::lock_guard<std::mutex> lk(g.mu);
            if (!complete(g, prompt, n_predict, temperature, top_k, top_p, text, prompt_tokens,
                          completion_tokens, hit_eog, err)) {
                return fail(500, err);
            }
        }

        json out = {
            {"id", entry_id("chatcmpl-inproc-")},
            {"object", "chat.completion"},
            {"created", 0},
            {"model", g.name},
            {"choices", json::array({{{"index", 0},
                                      {"message", {{"role", "assistant"}, {"content", text}}},
                                      // "stop" only when the model emitted its own end token; a
                                      // truncated answer must not claim it finished
                                      {"finish_reason", hit_eog ? "stop" : "length"}}})},
            {"usage", {{"prompt_tokens", prompt_tokens},
                       {"completion_tokens", completion_tokens},
                       {"total_tokens", prompt_tokens + completion_tokens}}},
        };
        res.set_content(out.dump(), "application/json");
    });

    std::printf("1bit llama-serve: listening on http://%s:%d (in-process, no child)\n", host.c_str(), port);
    if (!svr.listen(host.c_str(), port)) {
        std::fprintf(stderr, "1bit llama-serve: cannot bind %s:%d\n", host.c_str(), port);
        return 1;
    }
    return 0;
}
