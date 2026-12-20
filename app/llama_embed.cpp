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
// engine#3848 PR 0: the embedded llama-server foundation.
//
// The fork's server already has the answering code: `llama_server_run_with_handle(common_params&,
// argc, argv, llama_server_handle*)` runs one server instance on the calling thread without signal
// handlers or model resolution, and `llama_server_stop(handle)` asks it to stop. This file owns the
// process-wide lifecycle around it: environment merge/restore, the one-instance guard, the backend and
// stream-session-manager setup/teardown that llama-server's main() would otherwise do, and a joined
// server thread. No cpp-httplib type appears in this header or in the engine's callers: the server
// owns its vendored httplib 0.69 on a loopback port and serve's 0.47 client only sends HTTP to it.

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
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <dirent.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace {

struct env_save {
    std::string key;
    bool had = false;
    std::string value;
};

struct embed_state {
    std::mutex        mu;
    std::atomic<bool> active{false};   // start succeeded, until stop finishes
    std::atomic<bool> exited{false};   // server thread returned
    std::atomic<int>  rc{-999};
    std::unique_ptr<common_params> params;
    std::unique_ptr<llama_server_handle> handle;
    std::vector<std::string> argv_keep;
    std::vector<char *>      argv_ptrs;
    std::thread              th;
    std::vector<env_save>    saved_env;
    int                      threads_before = -1;
    int                      threads_after_stop = -1;
    long                     server_tid = 0;
};

embed_state g;

#if defined(__linux__)
int count_threads() {
    DIR * d = ::opendir("/proc/self/task");
    if (!d) return -1;
    int n = 0;
    while (struct dirent * e = ::readdir(d)) {
        if (e->d_name[0] != '.') ++n;
    }
    ::closedir(d);
    return n;
}
#else
int count_threads() { return -1; }
#endif

std::string env_key(const std::string & kv) {
    const size_t eq = kv.find('=');
    return eq == std::string::npos ? kv : kv.substr(0, eq);
}

std::string env_val(const std::string & kv) {
    const size_t eq = kv.find('=');
    return eq == std::string::npos ? std::string() : kv.substr(eq + 1);
}

void save_env(embed_state & s, const std::string & key) {
    for (const auto & e : s.saved_env) {
        if (e.key == key) return;
    }
    env_save e;
    e.key = key;
    if (const char * v = std::getenv(key.c_str())) {
        e.had = true;
        e.value = v;
    }
    s.saved_env.push_back(std::move(e));
}

void restore_env(embed_state & s) {
    for (auto it = s.saved_env.rbegin(); it != s.saved_env.rend(); ++it) {
#if defined(_WIN32)
        if (it->had) _putenv_s(it->key.c_str(), it->value.c_str());
        else _putenv_s(it->key.c_str(), "");
#else
        if (it->had) ::setenv(it->key.c_str(), it->value.c_str(), 1);
        else ::unsetenv(it->key.c_str());
#endif
    }
    s.saved_env.clear();
}

// Same rule as serve's Child environment merge: env_extra fills only variables the process did not
// already have; env_override replaces inherited values. Only keys that actually change are recorded
// for restore when the embedded server stops.
bool apply_env(embed_state & s, const std::vector<std::string> & env_extra,
               const std::vector<std::string> & env_override) {
    for (const auto & kv : env_extra) {
        const std::string key = env_key(kv);
        if (key.empty()) continue;
        if (std::getenv(key.c_str()) != nullptr) continue;
        save_env(s, key);
#if defined(_WIN32)
        if (_putenv_s(key.c_str(), env_val(kv).c_str()) != 0) return false;
#else
        if (::setenv(key.c_str(), env_val(kv).c_str(), 1) != 0) return false;
#endif
    }
    for (const auto & kv : env_override) {
        const std::string key = env_key(kv);
        if (key.empty()) continue;
        save_env(s, key);
#if defined(_WIN32)
        if (_putenv_s(key.c_str(), env_val(kv).c_str()) != 0) return false;
#else
        if (::setenv(key.c_str(), env_val(kv).c_str(), 1) != 0) return false;
#endif
    }
    return true;
}

}  // namespace

bool onebit_llama_embed_start(const std::vector<std::string> & argv,
                              const std::vector<std::string> & env_extra,
                              const std::vector<std::string> & env_override,
                              std::string & err) {
    std::lock_guard<std::mutex> lk(g.mu);
    if (g.active.load()) {
        err = "an embedded llama-server instance is already running (one instance at a time: the fork's stream-session manager is process-global)";
        return false;
    }
    if (argv.empty()) {
        err = "embedded llama-server: empty argv";
        return false;
    }
    // A previous stopped instance must have joined before a new one starts.
    if (g.th.joinable()) g.th.join();
    g.handle.reset();
    g.params.reset();
    g.argv_keep = argv;
    g.argv_ptrs.clear();
    g.argv_ptrs.reserve(g.argv_keep.size());
    for (auto & a : g.argv_keep) g.argv_ptrs.push_back(a.data());

    if (!apply_env(g, env_extra, env_override)) {
        err = "embedded llama-server: cannot apply environment";
        restore_env(g);
        return false;
    }

    static std::once_flag init_once;
    std::call_once(init_once, [] { common_init(); });

    llama_backend_init();
    // The engine's in-process build loads the out-of-tree backend module(s) beside 1bit; do the same
    // before the embedded fork loads its model (CPU builds have none, HRX packages have the module).
    onebit::onebit_llama_load_out_of_tree_backends();

    g.params = std::make_unique<common_params>();
    if (!common_params_parse(static_cast<int>(g.argv_ptrs.size()), g.argv_ptrs.data(), *g.params, LLAMA_EXAMPLE_SERVER)) {
        err = "embedded llama-server: common_params_parse failed for " + argv[0];
        g.params.reset();
        llama_backend_free();
        restore_env(g);
        return false;
    }

    server_stream_session_manager_start();

    // The fork's common logger starts one process-wide worker thread on first use; create it before the
    // baseline count so a stop measures only the server's threads, not this persistent logger helper.
    (void) common_log_main();
    g.handle = std::make_unique<llama_server_handle>();
    g.exited.store(false);
    g.rc.store(-999);
    g.threads_before = count_threads();
    g.threads_after_stop = -1;
    g.server_tid = 0;
    g.active.store(true);
    common_params * params = g.params.get();
    llama_server_handle * handle = g.handle.get();
    const int argc = static_cast<int>(g.argv_ptrs.size());
    char ** av = g.argv_ptrs.data();
    g.th = std::thread([params, handle, argc, av] {
#if defined(__linux__)
        g.server_tid = static_cast<long>(::syscall(SYS_gettid));
#endif
        const int rc = llama_server_run_with_handle(*params, argc, av, handle);
        g.rc.store(rc);
        g.exited.store(true);
    });
    return true;
}

void onebit_llama_embed_stop() {
    std::lock_guard<std::mutex> lk(g.mu);
    if (!g.active.load() && !g.th.joinable()) return;
    if (g.handle) llama_server_stop(g.handle.get());
    if (g.th.joinable()) g.th.join();
    g.threads_after_stop = count_threads();
    const int rc = g.rc.load();
    bool server_tid_gone = true;
#if defined(__linux__)
    if (g.server_tid > 0) {
        char path[128];
        std::snprintf(path, sizeof path, "/proc/self/task/%ld", g.server_tid);
        server_tid_gone = (::access(path, F_OK) != 0);
    }
#endif
    std::fprintf(stderr, "1bit serve: embedded llama-server stopped (thread joined, rc=%d, server_tid=%ld gone=%d, "
                         "threads %d -> %d)\n", rc, g.server_tid, int(server_tid_gone), g.threads_before,
                 g.threads_after_stop);
    g.handle.reset();
    g.params.reset();
    g.argv_keep.clear();
    g.argv_ptrs.clear();
    restore_env(g);
    g.active.store(false);
}

bool onebit_llama_embed_running() {
    std::lock_guard<std::mutex> lk(g.mu);
    return g.active.load() && !g.exited.load();
}

int onebit_llama_embed_exit_status() {
    std::lock_guard<std::mutex> lk(g.mu);
    if (!g.exited.load()) return -1;
    return g.rc.load();
}
