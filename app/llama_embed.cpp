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
// Copyright 2026 The 1bit Authors
//
//
//
//
// engine#3848 PR 0 + multi-instance RAG: the embedded llama-server foundation.
//
// The fork's server already has the answering code: `llama_server_run_with_handle(common_params&,
// argc, argv, llama_server_handle*)` runs one server instance on the calling thread without signal
// handlers or model resolution, and `llama_server_stop(handle)` asks it to stop. This file owns the
// process-wide lifecycle around several such instances: environment merge/restore, the backend and
// stream-session-manager setup/teardown that llama-server's main() would otherwise do, and one
// joined server thread per handle. No cpp-httplib type appears in this header or in the engine's
// callers: each server owns its vendored httplib 0.69 on a loopback port and serve's 0.47 client
// only sends HTTP to it.

#include "llama_embed.h"

#include "llama_backends.h"

#include "llama.h"

#include "arg.h"
#include "common.h"
#include "log.h"
#include "server-handle.h"
#include "server-stream.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace {

// One variable's value before any embedded instance claimed it.
struct env_original {
    bool had = false;
    std::string value;
};

// All instances and the process environment they share are guarded by g_mu. Each instance's stop
// also takes its own state mutex so two stops race safely while other instances keep serving.
struct embed_state;
std::mutex g_mu;
std::map<llama_embed_handle, std::shared_ptr<embed_state>> g_states;
std::map<std::string, env_original> g_env_original;
llama_embed_handle g_next_handle = 1;

struct embed_state {
    std::mutex mu;
    bool stopped = false;
    std::atomic<bool> exited{false};
    std::atomic<int> rc{-999};
    std::unique_ptr<common_params> params;
    std::unique_ptr<llama_server_handle> handle;
    std::vector<std::string> argv_keep;
    std::vector<char*> argv_ptrs;
    std::thread th;
    // Values this instance set (or inherited from another embedded instance's env_extra claim) and
    // holds until it is the last active claimant.
    std::map<std::string, std::string> env_values;
    long server_tid = 0;
};

std::string env_key(const std::string & kv) {
    const size_t eq = kv.find('=');
    return eq == std::string::npos ? kv : kv.substr(0, eq);
}

std::string env_val(const std::string & kv) {
    const size_t eq = kv.find('=');
    return eq == std::string::npos ? std::string() : kv.substr(eq + 1);
}

void set_env_value(const std::string & key, const std::string & value) {
#if defined(_WIN32)
    _putenv_s(key.c_str(), value.c_str());
#else
    ::setenv(key.c_str(), value.c_str(), 1);
#endif
}

void unset_env_value(const std::string & key) {
#if defined(_WIN32)
    _putenv_s(key.c_str(), "");
#else
    ::unsetenv(key.c_str());
#endif
}

// The environment is process-global, so several embedded instances cannot each have a different
// value for the same key. Merge each instance's env_extra/env_override against the ORIGINAL
// environment (the value before any embedded instance claimed the key), the same way a child's
// merge_env sees the serve process's environment:
//  - env_extra is an offer: it applies only when the original environment did not have the key;
//    if another active instance already claimed it, this instance holds the same value so stopping
//    the first does not remove it from the second.
//  - env_override always wins and must agree with any other active claimant.
bool collect_env(const std::vector<std::string> & env_extra,
                 const std::vector<std::string> & env_override,
                 std::map<std::string, std::string> & out,
                 std::string & err) {
    out.clear();
    auto active_value = [&](const std::string & key, std::string & value) -> bool {
        for (const auto & it : g_states) {
            const auto f = it.second->env_values.find(key);
            if (f != it.second->env_values.end()) {
                value = f->second;
                return true;
            }
        }
        return false;
    };
    for (const auto & kv : env_extra) {
        const std::string key = env_key(kv);
        if (key.empty()) continue;
        const auto orig = g_env_original.find(key);
        if (orig != g_env_original.end()) {
            if (orig->second.had) continue;  // the caller's original value wins
            const char * cur = std::getenv(key.c_str());
            out.emplace(key, cur != nullptr ? std::string(cur) : env_val(kv));
            continue;
        }
        if (std::getenv(key.c_str()) != nullptr) continue;
        out.emplace(key, env_val(kv));
    }
    for (const auto & kv : env_override) {
        const std::string key = env_key(kv);
        if (key.empty()) continue;
        const std::string value = env_val(kv);
        std::string have;
        if (active_value(key, have) && have != value) {
            err = "environment variable " + key + " has conflicting values across embedded llama-server instances";
            return false;
        }
        out[key] = value;
    }
    // An env_extra claim may still conflict with another instance's env_override on the same key.
    for (const auto & kv : out) {
        std::string have;
        if (active_value(kv.first, have) && have != kv.second) {
            err = "environment variable " + kv.first + " has conflicting values across embedded llama-server instances";
            return false;
        }
    }
    return true;
}

// Apply the instance's collected environment values under g_mu and record the original value of
// each newly claimed key. Returns false if setenv fails (after rolling back this instance's keys).
bool claim_env(embed_state & s, const std::map<std::string, std::string> & values, std::string & err) {
    for (const auto & kv : values) {
        if (g_env_original.find(kv.first) == g_env_original.end()) {
            env_original orig;
            if (const char * v = std::getenv(kv.first.c_str())) {
                orig.had = true;
                orig.value = v;
            }
            g_env_original.emplace(kv.first, std::move(orig));
        }
        set_env_value(kv.first, kv.second);
        s.env_values.emplace(kv.first, kv.second);
    }
    for (const auto & kv : values) {
        const char * cur = std::getenv(kv.first.c_str());
        if (cur == nullptr || kv.second != cur) {
            err = "cannot apply environment variable " + kv.first;
            return false;
        }
    }
    return true;
}

// Release this instance's claims: if another active instance holds the key, keep its value;
// otherwise restore the original environment. Caller holds g_mu.
void release_env(embed_state & s) {
    for (const auto & kv : s.env_values) {
        std::string other;
        bool held = false;
        for (const auto & it : g_states) {
            if (it.second.get() == &s) continue;
            const auto f = it.second->env_values.find(kv.first);
            if (f != it.second->env_values.end()) {
                other = f->second;
                held = true;
                break;
            }
        }
        if (held) {
            set_env_value(kv.first, other);
            continue;
        }
        const auto orig = g_env_original.find(kv.first);
        if (orig != g_env_original.end()) {
            if (orig->second.had) set_env_value(kv.first, orig->second.value);
            else unset_env_value(kv.first);
            g_env_original.erase(orig);
        }
    }
    s.env_values.clear();
}

}  // namespace

llama_embed_handle onebit_llama_embed_start(const std::vector<std::string> & argv,
                                             const std::vector<std::string> & env_extra,
                                             const std::vector<std::string> & env_override,
                                             std::string & err) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (argv.empty()) {
        err = "embedded llama-server: empty argv";
        return 0;
    }

    auto state = std::make_shared<embed_state>();
    std::map<std::string, std::string> env_values;
    if (!collect_env(env_extra, env_override, env_values, err)) return 0;

    state->argv_keep = argv;
    state->argv_ptrs.reserve(state->argv_keep.size());
    for (auto & a : state->argv_keep) state->argv_ptrs.push_back(a.data());

    if (!claim_env(*state, env_values, err)) {
        // claims made before the failure are part of env_values; remove them under our lock
        release_env(*state);
        return 0;
    }

    static std::once_flag init_once;
    std::call_once(init_once, [] { common_init(); });

    llama_backend_init();
    // The engine's in-process build loads the out-of-tree backend module(s) beside 1bit; do the same
    // before the embedded fork loads its model (CPU builds have none, HRX packages have the module).
    onebit::onebit_llama_load_out_of_tree_backends();

    state->params = std::make_unique<common_params>();
    if (!common_params_parse(static_cast<int>(state->argv_ptrs.size()), state->argv_ptrs.data(), *state->params, LLAMA_EXAMPLE_SERVER)) {
        err = "embedded llama-server: common_params_parse failed for " + argv[0];
        state->params.reset();
        llama_backend_free();
        release_env(*state);
        return 0;
    }

    server_stream_session_manager_start();

    // The fork's common logger starts one process-wide worker thread on first use; create it before the
    // baseline count so a stop measures only the server's threads, not this persistent logger helper.
    (void) common_log_main();
    state->handle = std::make_unique<llama_server_handle>();
    state->exited.store(false);
    state->rc.store(-999);
    state->server_tid = 0;

    const llama_embed_handle id = g_next_handle++;
    g_states.emplace(id, state);

    common_params * params = state->params.get();
    llama_server_handle * handle = state->handle.get();
    const int argc = static_cast<int>(state->argv_ptrs.size());
    char ** av = state->argv_ptrs.data();
    try {
        state->th = std::thread([state, params, handle, argc, av] {
#if defined(__linux__)
            const long tid = static_cast<long>(::syscall(SYS_gettid));
            if (tid > 0) state->server_tid = tid;
#endif
            const int rc = llama_server_run_with_handle(*params, argc, av, handle);
            state->rc.store(rc);
            state->exited.store(true);
        });
    } catch (const std::exception & e) {
        err = std::string("embedded llama-server: cannot start server thread: ") + e.what();
        g_states.erase(id);
        state->handle.reset();
        state->params.reset();
        // server_stream_session_manager_start() was paired with a manager stop in the server clean_up
        // that never ran; release the pair here as the fork's stop is also reference-counted.
        server_stream_session_manager_stop();
        llama_backend_free();
        release_env(*state);
        return 0;
    }
    return id;
}

void onebit_llama_embed_stop(llama_embed_handle id) {
    std::shared_ptr<embed_state> state;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        const auto it = g_states.find(id);
        if (it == g_states.end()) return;
        state = it->second;
    }
    std::lock_guard<std::mutex> state_lk(state->mu);
    if (state->stopped) return;
    if (state->handle) llama_server_stop(state->handle.get());
    if (state->th.joinable()) state->th.join();
    const int rc = state->rc.load();
    bool server_tid_gone = false;
#if defined(__linux__)
    if (state->server_tid > 0) {
        char path[128];
        std::snprintf(path, sizeof path, "/proc/self/task/%ld", state->server_tid);
        // /proc may still show the exited task briefly after pthread_join returns; poll briefly so the log
        // reflects a joined thread rather than a procfs removal race (the test asserts gone=1).
        for (int i = 0; i < 200; ++i) {
            if (::access(path, F_OK) != 0) { server_tid_gone = true; break; }
            ::usleep(5000);
        }
    }
#endif
    std::fprintf(stderr, "1bit serve: embedded llama-server stopped (thread joined, rc=%d, server_tid=%ld gone=%d)\n",
                 rc, state->server_tid, int(server_tid_gone));
    state->handle.reset();
    state->params.reset();
    state->argv_keep.clear();
    state->argv_ptrs.clear();
    {
        std::lock_guard<std::mutex> lk(g_mu);
        release_env(*state);
        g_states.erase(id);
    }
    state->stopped = true;
}

bool onebit_llama_embed_running(llama_embed_handle id) {
    std::shared_ptr<embed_state> state;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        const auto it = g_states.find(id);
        if (it == g_states.end()) return false;
        state = it->second;
    }
    return !state->exited.load();
}

int onebit_llama_embed_exit_status(llama_embed_handle id) {
    std::shared_ptr<embed_state> state;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        const auto it = g_states.find(id);
        if (it == g_states.end()) return -1;
        state = it->second;
    }
    if (!state->exited.load()) return -1;
    return state->rc.load();
}
