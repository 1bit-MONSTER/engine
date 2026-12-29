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

// engine#3883 Windows step 1: the handful of POSIX calls the tree's unit tests and tools use that MinGW-w64 does not
// declare, so a MinGW build of `1bit.exe` -- which CMake orders after those tests (ci.yml builds `onebit`, and each
// test hangs off it with add_dependencies) -- compiles them unchanged. CMakeLists.txt force-includes this header in
// MinGW builds only; Linux and macOS never see it. These are the calls' documented meanings, not stubs: a test that
// needs real POSIX behaviour (symlinks, fork, mmap) still guards itself, and only the tests registered for Windows
// (label `windows`) run under Wine.
#pragma once
#if defined(_WIN32) && defined(__MINGW32__)

#ifndef _USE_MATH_DEFINES
#define _USE_MATH_DEFINES   // M_PI and friends from <math.h>, as glibc gives them by default
#endif

#include <direct.h>
#include <errno.h>
#include <fcntl.h>
#include <io.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#ifdef __cplusplus
extern "C" {
#endif

// setenv(name, value, overwrite) / unsetenv(name), on the CRT's own environment (what getenv reads)
static inline int onebit_compat_setenv(const char* name, const char* value, int overwrite) {
    if (!name || !*name || strchr(name, '=')) { errno = EINVAL; return -1; }
    if (!overwrite && getenv(name)) return 0;
    return _putenv_s(name, value ? value : "") == 0 ? 0 : -1;
}
static inline int onebit_compat_unsetenv(const char* name) {
    if (!name || !*name || strchr(name, '=')) { errno = EINVAL; return -1; }
    return _putenv_s(name, "") == 0 ? 0 : -1;   // an empty value removes the variable on Windows
}
#define setenv onebit_compat_setenv
#define unsetenv onebit_compat_unsetenv

// mkdtemp(template ending in XXXXXX): a unique name, then the directory, retried on a collision
static inline char* onebit_compat_mkdtemp(char* tmpl) {
    const size_t n = tmpl ? strlen(tmpl) : 0;
    if (n < 6 || strcmp(tmpl + n - 6, "XXXXXX") != 0) { errno = EINVAL; return NULL; }
    for (int attempt = 0; attempt < 100; attempt++) {
        memcpy(tmpl + n - 6, "XXXXXX", 6);
        if (_mktemp_s(tmpl, n + 1) != 0) return NULL;
        if (_mkdir(tmpl) == 0) return tmpl;
        if (errno != EEXIST) return NULL;
    }
    return NULL;
}
#define mkdtemp onebit_compat_mkdtemp

// realpath(path, resolved): an absolute path (no symlink resolution: Windows paths have no POSIX symlinks here)
static inline char* onebit_compat_realpath(const char* path, char* resolved) {
    return _fullpath(resolved, path, resolved ? _MAX_PATH : 0);
}
#define realpath onebit_compat_realpath

// gmtime_r / localtime_r: the CRT's reentrant forms are gmtime_s / localtime_s, with the arguments swapped
#include <time.h>
static inline struct tm* onebit_compat_gmtime_r(const time_t* t, struct tm* out) {
    return gmtime_s(out, t) == 0 ? out : NULL;
}
static inline struct tm* onebit_compat_localtime_r(const time_t* t, struct tm* out) {
    return localtime_s(out, t) == 0 ? out : NULL;
}
#define gmtime_r onebit_compat_gmtime_r
#define localtime_r onebit_compat_localtime_r

// open() flags the CRT lacks. O_CLOEXEC: CRT handles are not inherited by CreateProcess unless asked for (serve's
// Child passes bInheritHandles = FALSE), so 0 keeps the meaning. O_NOFOLLOW has NO Windows equivalent here: as 0 the
// open follows an NTFS symlink, so the symlink-swap guard it gives on POSIX does not hold on Windows. Its one user,
// app/plan_run_log.h, writes --pm run logs, and --pm's plan runner is refused on Windows (app/pm_plan.cpp).
#ifndef O_CLOEXEC
#define O_CLOEXEC 0
#endif
#ifndef O_NOFOLLOW
#define O_NOFOLLOW 0
#endif

// lstat: the CRT has no POSIX symlinks to tell apart, so it is stat (a test that needs symlinks guards itself)
static inline int onebit_compat_lstat(const char* path, struct stat* st) { return stat(path, st); }
#define lstat onebit_compat_lstat

#ifdef __cplusplus
}  // extern "C"
// mkdir(path, mode): Windows directories have no POSIX mode bits
inline int mkdir(const char* path, int /*mode*/) { return _mkdir(path); }
#endif

#endif  // _WIN32 && __MINGW32__
