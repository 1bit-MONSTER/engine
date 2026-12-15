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

// hrx-keepalive: hold HRX0 open, idle, in a second process for as long as one HRX server runs (engine#4452).
//
// Why: on this box an HRX server's code publication (the queue packet that makes freshly compiled kernels resident)
// can be left unexecuted while the GPU is otherwise idle, and it only completes when ANOTHER process creates and
// destroys KFD queues -- until 12-15 that was the console TUI's `llama-server --list-devices` every ~121 s, which is
// why first long prefills took 121, 242 ... 1100 s. Measured on box-hold tickets (engine#4452 comment 7726343982):
// fresh 27B servers stalled in 30/30 rounds with no second process on the device and in 0/20 with an idle second
// process holding queues, busy or not. A KFD process is one per address space, so the server cannot do this for
// itself: it takes another process. This is that process. It is a mitigation; the runtime cause stays open.
//
// It opens the device through the same runtime the server uses -- the server's own libggml (and libggml-hrx.so when
// the backend is a module) from --lib-dir, so libhrx and the HSA runtime are the server's -- inits one HRX0 backend,
// which creates the runtime's queues, and then sleeps. It never submits work.
//
// It must never outlive its server (nothing stays on HRX0 between tickets):
//   * PR_SET_PDEATHSIG(SIGKILL): the kernel kills it when its parent dies, SIGKILL included;
//   * it polls the parent and --watch PID (the server, when the parent is a script) every 200 ms and exits when either
//     is gone or the parent changed (re-parented to init/a subreaper).
// Exit codes: 0 the watched process ended, 2 usage, 3 the runtime or device could not be opened (the server is not
// affected: the caller logs it and goes on).
//
// Build: cc -O2 -o hrx-keepalive tools/hrx-keepalive.c -ldl   (no ggml headers: the six entry points are declared here)

#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <time.h>
#include <unistd.h>

typedef void* (*fn_by_name)(const char*);
typedef void* (*fn_load)(const char*);
typedef void* (*fn_init)(void*, const char*);
typedef const char* (*fn_str)(void*);

static pid_t g_parent, g_watch;

static int alive(pid_t p) { return p <= 0 || kill(p, 0) == 0 || errno == EPERM; }
static int should_run(void) { return getppid() == g_parent && alive(g_watch); }

static void usage(void) {
    fprintf(stderr,
            "usage: hrx-keepalive --lib-dir DIR [--device HRX0] [--watch PID]\n"
            "  DIR holds the HRX server's libggml.so (and libggml-hrx.so when the backend is a module)\n"
            "  off: do not start it (ONEBIT_HRX_KEEPALIVE=0 / HW_GATE_HRX_KEEPALIVE=0)\n");
}

int main(int argc, char** argv) {
    const char* lib_dir = NULL;
    const char* device = "HRX0";
    g_parent = getppid();
    // first thing, before any library loads: if the parent dies from here on, so do we
    prctl(PR_SET_PDEATHSIG, SIGKILL);
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--lib-dir") && i + 1 < argc) lib_dir = argv[++i];
        else if (!strcmp(argv[i], "--device") && i + 1 < argc) device = argv[++i];
        else if (!strcmp(argv[i], "--watch") && i + 1 < argc) g_watch = (pid_t)atoi(argv[++i]);
        else { usage(); return 2; }
    }
    if (!lib_dir) { usage(); return 2; }
    if (getppid() != g_parent || !alive(g_watch)) return 0;   // gone before the death signal was armed

    char path[4096];
    snprintf(path, sizeof path, "%s/libggml.so", lib_dir);
    void* ggml = dlopen(path, RTLD_NOW | RTLD_GLOBAL);
    if (!ggml) {
        snprintf(path, sizeof path, "%s/libggml.so.0", lib_dir);
        ggml = dlopen(path, RTLD_NOW | RTLD_GLOBAL);
    }
    if (!ggml) { fprintf(stderr, "hrx-keepalive: cannot load %s/libggml.so: %s\n", lib_dir, dlerror()); return 3; }
    fn_by_name by_name = (fn_by_name)dlsym(RTLD_DEFAULT, "ggml_backend_dev_by_name");
    fn_load load = (fn_load)dlsym(RTLD_DEFAULT, "ggml_backend_load");
    fn_init init = (fn_init)dlsym(RTLD_DEFAULT, "ggml_backend_dev_init");
    fn_str desc = (fn_str)dlsym(RTLD_DEFAULT, "ggml_backend_dev_description");
    if (!by_name || !init) { fprintf(stderr, "hrx-keepalive: %s lacks the ggml backend API\n", path); return 3; }
    void* dev = by_name(device);
    if (!dev && load) {   // a module build: the HRX backend is libggml-hrx.so beside the server
        snprintf(path, sizeof path, "%s/libggml-hrx.so", lib_dir);
        if (!access(path, R_OK)) load(path);
        dev = by_name(device);
    }
    if (!dev) { fprintf(stderr, "hrx-keepalive: no %s device in %s\n", device, lib_dir); return 3; }
    void* backend = init(dev, NULL);
    if (!backend) { fprintf(stderr, "hrx-keepalive: %s did not open\n", device); return 3; }
    fprintf(stderr,
            "hrx-keepalive: holding %s (%s) open, idle, for pid %d: an HRX code publication on an otherwise idle device "
            "can wait for another process's queues (engine#4452 comment 7726343982); off: ONEBIT_HRX_KEEPALIVE=0\n",
            device, desc ? desc(dev) : "?", (int)(g_watch > 0 ? g_watch : g_parent));
    const struct timespec tick = {0, 200 * 1000 * 1000};
    while (should_run()) nanosleep(&tick, NULL);
    // no teardown: exiting is what releases the device, and a teardown that blocked would keep it
    _exit(0);
}
