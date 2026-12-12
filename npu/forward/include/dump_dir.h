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

// dump_dir.h -- whether an env-gated dump is on, and the one directory it may write into (engine#205-#208).
//
// The two audio dumps added for engine#3864 took their directory from the variable's VALUE
// (`ONEBIT_AUDIO_DUMP=<prefix>`, `ONEBIT_AUDIO_DUMP_NODES=<dir>[:<max>]`), so the path handed to open() was built from
// user input: CodeQL reports those four opens as cpp/path-injection (engine code-scanning #205-#208,
// app/audio_verb.cpp:333/337/349/353), and it also let a caller point a 0600 activation dump at any writable path.
//
// Both variables are now SWITCHES:
//   set, non-empty, not "0"  = on. Every other value reads as off, and no value ever reaches a path.
// The directory is fixed: `onebit-audio-dump` in the working directory, 0700. An operator chooses whether the dump
// happens, never where. A directory that cannot be created -- or that exists as anything but a plain directory, since a
// symlink planted at that name would redirect the dump somewhere else -- is reported once on stderr and skips the dump.
// The dump is a debug aid, so it never aborts the run.
//
// ONEBIT_AUDIO_DUMP_NODES still takes `:<max>` (how many nodes to write). Only the digits are read, as an integer.
// Plain C, so .c and .cpp sources share it; the flag that makes the message print once is per translation unit.
#pragma once

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <direct.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "file_create.h"  // onebit_fopen_private_wb: every dump file is 0600 and refuses a symlink

// on = set, non-empty, not "0".
static inline int onebit_dump_on(const char* name) {
    const char* v = getenv(name);
    return v != NULL && v[0] != '\0' && strcmp(v, "0") != 0;
}

// The `:<max>` of a value like "<anything>:64", digits only. Anything else (no colon, an empty or non-numeric suffix)
// leaves the fallback -- and no part of the value is ever used as a path.
static inline size_t onebit_dump_max(const char* name, size_t fallback) {
    const char* v = getenv(name);
    if (v == NULL) return fallback;
    const char* c = strrchr(v, ':');
    if (c == NULL || c[1] == '\0') return fallback;
    for (const char* p = c + 1; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return fallback;
    }
    return (size_t)strtoul(c + 1, NULL, 10);
}

// The fixed dump directory, created 0700 if it is not there yet, or NULL when it cannot be used (reported once).
static inline const char* onebit_dump_dir(void) {
    static int reported = 0;  // the dump is a debug aid: its failure is said once, and the run goes on
    static const char kDir[] = "onebit-audio-dump";
    char why[256];
    why[0] = '\0';

#if defined(_WIN32)
    if (_mkdir(kDir) != 0 && errno != EEXIST) {
        snprintf(why, sizeof why, "cannot be created: %s", strerror(errno));
    }
#else
    struct stat st;
    if (lstat(kDir, &st) == 0) {
        // Refused here rather than followed: the openers refuse a symlink at the final component, and this is the
        // component that decides what every final component is under.
        if (!S_ISDIR(st.st_mode)) {
            snprintf(why, sizeof why, "exists but is not a plain directory (a symlink or a file)");
        }
    } else if (errno != ENOENT) {
        snprintf(why, sizeof why, "cannot be inspected: %s", strerror(errno));
    } else if (mkdir(kDir, S_IRWXU) != 0) {
        snprintf(why, sizeof why, "cannot be created: %s", strerror(errno));
    }
    // 0700 either way: mkdir applies the umask, and a directory that was already there may be wider (only ever narrows).
    if (why[0] == '\0' && chmod(kDir, S_IRWXU) != 0) {
        snprintf(why, sizeof why, "cannot be narrowed to 0700: %s", strerror(errno));
    }
#endif

    if (why[0] != '\0') {
        if (!reported) {
            reported = 1;
            fprintf(stderr, "onebit: the dump directory \"%s\" %s; dumps are skipped\n", kDir, why);
        }
        return NULL;
    }
    return kDir;
}

// One dump file, `<dir>/w<w>-<what>`, written through the 0600, no-symlink-follow opener: the payload as raw bytes, or as
// text (the `.dims` beside it). `what` is a literal the caller chooses -- never anything from the environment -- so the
// only thing that varies with an operator's setting is whether these run. Returns 1 when the file was written.
static inline int onebit_dump_bytes(const char* dir, int w, const char* what, const void* data, size_t bytes) {
    char path[512];
    if (snprintf(path, sizeof path, "%s/w%d-%s", dir, w, what) >= (int)sizeof path) return 0;
    FILE* f = onebit_fopen_private_wb(path);
    if (f == NULL) return 0;
    const size_t wrote = bytes == 0 ? 0 : fwrite(data, 1, bytes, f);
    return fclose(f) == 0 && wrote == bytes;
}

static inline int onebit_dump_f32(const char* dir, int w, const char* what, const float* data, size_t count) {
    return onebit_dump_bytes(dir, w, what, data, count * sizeof(float));
}

static inline int onebit_dump_text(const char* dir, int w, const char* what, const char* text) {
    return onebit_dump_bytes(dir, w, what, text, strlen(text));
}
